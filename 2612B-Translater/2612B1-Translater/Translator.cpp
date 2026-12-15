#include "Translator.h"

#include <QAudioDevice>
#include <QFileInfo>
#include <QMediaDevices>
#include <QRegularExpression>
#include <QTextBoundaryFinder>
#include <QtConcurrentRun>

#include <algorithm>
#include <utility>
#include <vector>

#include "sherpa-onnx/c-api/c-api.h"

namespace {

QString sentenceLines(const QString &text)
{
    const QString normalized = text.simplified();
    QTextBoundaryFinder boundary(QTextBoundaryFinder::Sentence, normalized);
    QStringList lines;
    qsizetype start = 0;
    for (qsizetype end = boundary.toNextBoundary(); end >= 0; end = boundary.toNextBoundary()) {
        const QString sentence = normalized.mid(start, end - start).trimmed();
        if (!sentence.isEmpty())
            lines.append(sentence);
        start = end;
    }
    return lines.join(u'\n');
}

qsizetype wordCount(const QString &text)
{
    return text.isEmpty() ? 0 : text.count(u' ') + 1;
}

QString reviseRecentWords(const QString &visible, const QString &revision, qsizetype &lockedWords)
{
    constexpr qsizetype editableWords = 3;
    static const QRegularExpression word(QStringLiteral(R"(\S+)"));
    QList<qsizetype> wordEnds;
    auto previous = word.globalMatch(visible);
    while (previous.hasNext())
        wordEnds.append(previous.next().capturedEnd());

    // Once shown outside the editable tail, a word stays locked even if the tail shrinks.
    lockedWords = std::max(lockedWords, wordEnds.size() - editableWords);
    if (lockedWords == 0)
        return revision.isEmpty() ? visible : revision;

    auto updated = word.globalMatch(revision);
    for (qsizetype i = 0; i < lockedWords && updated.hasNext(); ++i)
        updated.next();
    if (!updated.hasNext())
        return visible;

    return visible.left(wordEnds[lockedWords - 1]) + u' '
        + revision.mid(updated.next().capturedStart());
}

} // namespace

Translator::Recognizer Translator::loadRecognizer(const QDir &model)
{
    const auto encoder = model.filePath("tiny-encoder.onnx").toUtf8();
    const auto decoder = model.filePath("tiny-decoder.onnx").toUtf8();
    const auto tokens = model.filePath("tiny-tokens.txt").toUtf8();

    SherpaOnnxOfflineRecognizerConfig config{};
    config.feat_config.sample_rate = 16000;
    config.feat_config.feature_dim = 80;
    config.decoding_method = "greedy_search";
    config.model_config.num_threads = 2;
    config.model_config.provider = "cpu";
    config.model_config.tokens = tokens.constData();
    config.model_config.whisper.encoder = encoder.constData();
    config.model_config.whisper.decoder = decoder.constData();
    config.model_config.whisper.language = "";
    config.model_config.whisper.task = "translate";

    return Recognizer(SherpaOnnxCreateOfflineRecognizer(&config),
                      SherpaOnnxDestroyOfflineRecognizer);
}

Translator::Translation Translator::translate(const QDir &model, Recognizer recognizer,
                                              const QByteArray &audio, const QAudioFormat &format)
{
    const int channels = format.channelCount();
    const int sampleBytes = format.bytesPerSample();
    const int frameBytes = format.bytesPerFrame();
    const auto frameCount = audio.size() / frameBytes;
    std::vector<float> samples(frameCount);
    double energy = 0;
    for (qsizetype frame = 0; frame < frameCount; ++frame) {
        const char *data = audio.constData() + frame * frameBytes;
        float sum = 0;
        for (int channel = 0; channel < channels; ++channel)
            sum += format.normalizedSampleValue(data + channel * sampleBytes);
        samples[frame] = sum / channels;
        energy += samples[frame] * samples[frame];
    }

    // Skip near-silent input so Whisper does not generate text during pauses.
    constexpr double silenceRms = 0.003;
    if (energy < silenceRms * silenceRms * frameCount)
        return {recognizer, {}, {}};

    if (!recognizer)
        recognizer = loadRecognizer(model);
    if (!recognizer)
        return {{}, {}, QStringLiteral("Could not load the Whisper model.")};

    const std::unique_ptr<const SherpaOnnxOfflineStream, decltype(&SherpaOnnxDestroyOfflineStream)>
        stream(SherpaOnnxCreateOfflineStream(recognizer.get()), SherpaOnnxDestroyOfflineStream);
    if (!stream)
        return {recognizer, {}, QStringLiteral("Could not create a recognition stream.")};

    SherpaOnnxAcceptWaveformOffline(stream.get(), format.sampleRate(), samples.data(),
                                   static_cast<int>(samples.size()));
    SherpaOnnxDecodeOfflineStream(recognizer.get(), stream.get());
    const std::unique_ptr<const SherpaOnnxOfflineRecognizerResult,
                          decltype(&SherpaOnnxDestroyOfflineRecognizerResult)>
        result(SherpaOnnxGetOfflineStreamResult(stream.get()), SherpaOnnxDestroyOfflineRecognizerResult);
    const auto text = result ? QString::fromUtf8(result->text).trimmed() : QString{};
    return {recognizer, text, {}};
}

Translator::Translator(const QDir &model)
    : m_model(model)
{
    connect(&m_translation, &QFutureWatcher<Translation>::finished, this, [this] {
        const auto result = m_translation.result();
        m_recognizer = result.recognizer;
        m_processing = false;
        if (!result.error.isEmpty()) {
            closeMicrophone();
            resetAudio();
            m_draft.clear();
            m_status = result.error;
            emit changed();
            return;
        }

        const QString revision = result.text.simplified();
        // A shorter decode may have omitted speech that was already shown.
        const bool keepsLength = wordCount(revision) >= wordCount(m_draft);
        if (m_decodingFinal) {
            auto text = sentenceLines(keepsLength
                ? reviseRecentWords(m_draft, revision, m_lockedWords)
                : m_draft);
            if (!text.isEmpty()) {
                if (!m_transcript.isEmpty())
                    m_transcript += m_continueLine ? u' ' : u'\n';

                m_continueLine = m_decodingContinuation && !text.endsWith(u'?') && !text.endsWith(u'!');
                if (m_continueLine) {
                    while (text.endsWith(u'.'))
                        text.chop(1);
                    if (!text.isEmpty() && !text.endsWith(u','))
                        text += u',';
                }
                m_transcript += text;
            }
            m_draft.clear();
            m_lockedWords = 0;
        } else if (m_decodingUtterance == m_utteranceId && keepsLength && !revision.isEmpty()) {
            m_draft = reviseRecentWords(m_draft, revision, m_lockedWords);
        }

        translatePending();
        emit changed();
    });
}

QString Translator::transcript() const
{
    if (m_draft.isEmpty() || m_transcript.isEmpty())
        return m_transcript + m_draft;
    return m_transcript + (m_continueLine ? u' ' : u'\n') + m_draft;
}

bool Translator::listening() const { return m_listening; }
bool Translator::processing() const { return m_processing; }

void Translator::start()
{
    if (listening() || processing())
        return;

    for (const auto *name : {"tiny-encoder.onnx", "tiny-decoder.onnx", "tiny-tokens.txt"}) {
        const QFileInfo file(m_model.filePath(QString::fromLatin1(name)));
        if (!file.isFile() || !file.isReadable()) {
            m_status = QStringLiteral("Missing or unreadable model file %1").arg(file.absoluteFilePath());
            emit changed();
            return;
        }
    }

    const auto microphone = QMediaDevices::defaultAudioInput();
    if (microphone.isNull()) {
        m_status = QStringLiteral("No default microphone found.");
        emit changed();
        return;
    }

    QAudioFormat format;
    format.setChannelCount(1);
    format.setSampleRate(16000);
    format.setSampleFormat(QAudioFormat::Int16);
    if (!microphone.isFormatSupported(format))
        format = microphone.preferredFormat();
    if (!format.isValid()) {
        m_status = QStringLiteral("The microphone did not provide a usable audio format.");
        emit changed();
        return;
    }

    m_audio = std::make_unique<QAudioSource>(microphone, format);
    m_format = m_audio->format();
    resetAudio();
    m_input = m_audio->start();
    if (!m_input || m_audio->error() != QAudio::NoError) {
        closeMicrophone();
        m_status = QStringLiteral("Could not start the microphone.");
        emit changed();
        return;
    }

    m_transcript.clear();
    m_continueLine = false;
    m_draft.clear();
    m_listening = true;
    m_status = QStringLiteral("Listening… English text appears as you speak.");
    connect(m_input, &QIODevice::readyRead, this, [this] {
        if (m_listening && m_input)
            acceptAudio(m_input->readAll());
    });
    connect(m_audio.get(), &QAudioSource::stateChanged, this, [this](QAudio::State state) {
        if (m_listening && state == QAudio::StoppedState && m_audio->error() != QAudio::NoError) {
            m_listening = false;
            resetAudio();
            m_draft.clear();
            m_status = QStringLiteral("Microphone capture failed.");
            emit changed();
        }
    });
    emit changed();
}

void Translator::stop()
{
    if (!listening())
        return;

    if (m_input)
        acceptAudio(m_input->readAll());
    closeMicrophone();
    finishUtterance(false);
    m_status = QStringLiteral("Finishing translation…");
    translatePending();
    emit changed();
}

void Translator::closeMicrophone()
{
    m_listening = false;
    m_input.clear();
    m_audio.reset();
}

void Translator::resetAudio()
{
    m_buffer.clear();
    m_utterance.clear();
    m_finalAudio.clear();
    m_lockedWords = 0;
    m_quietBlocks = 0;
    m_speechBlocks = 0;
    m_previewBytes = 0;
    ++m_utteranceId;
}

bool Translator::hasSpeech(const char *block, qsizetype bytes) const
{
    constexpr double silenceRms = 0.006;
    const int sampleBytes = m_format.bytesPerSample();
    double energy = 0;
    for (qsizetype i = 0; i < bytes; i += sampleBytes) {
        const float sample = m_format.normalizedSampleValue(block + i);
        energy += sample * sample;
    }
    return energy >= silenceRms * silenceRms * (bytes / sampleBytes);
}

void Translator::acceptAudio(const QByteArray &audio)
{
    m_buffer.append(audio);
    const qsizetype blockBytes = m_format.bytesForDuration(20000);
    const qsizetype maxUtteranceBytes = m_format.bytesForDuration(15000000);
    qsizetype consumed = 0;
    while (m_buffer.size() - consumed >= blockBytes) {
        const char *block = m_buffer.constData() + consumed;
        if (hasSpeech(block, blockBytes)) {
            ++m_speechBlocks;
            m_quietBlocks = 0;
        } else if (!m_utterance.isEmpty()) {
            ++m_quietBlocks;
        }

        if (m_speechBlocks > 0)
            m_utterance.append(block, blockBytes);
        // 35 blocks of 20 ms mark a 700 ms pause.
        if (m_quietBlocks >= 35)
            finishUtterance(false);
        else if (m_utterance.size() >= maxUtteranceBytes)
            finishUtterance(true);
        consumed += blockBytes;
    }
    m_buffer.remove(0, consumed);
    translatePending();
}

void Translator::finishUtterance(bool continuation)
{
    if (m_speechBlocks >= 8)
        m_finalAudio.enqueue({std::exchange(m_utterance, {}), continuation});
    m_utterance.clear();
    m_quietBlocks = 0;
    m_speechBlocks = 0;
    m_previewBytes = 0;
    ++m_utteranceId;
}

void Translator::translatePending()
{
    if (m_processing)
        return;

    QByteArray audio;
    const qsizetype previewInterval = m_format.bytesForDuration(500000);
    m_decodingFinal = !m_finalAudio.isEmpty();
    if (m_decodingFinal) {
        auto segment = m_finalAudio.dequeue();
        audio = std::move(segment.audio);
        m_decodingContinuation = segment.continuation;
    } else if (m_listening && m_quietBlocks < 25
               && m_utterance.size() - m_previewBytes >= previewInterval) {
        audio = m_utterance;
        m_previewBytes = audio.size();
    } else {
        if (m_status == QStringLiteral("Finishing translation…"))
            m_status = QStringLiteral("Listening stopped.");
        return;
    }

    m_decodingUtterance = m_utteranceId;
    m_processing = true;
    m_translation.setFuture(QtConcurrent::run(translate, m_model, m_recognizer, audio, m_format));
    emit changed();
}
