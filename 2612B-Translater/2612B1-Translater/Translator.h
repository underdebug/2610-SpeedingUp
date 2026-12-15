#pragma once

#include <QAudioFormat>
#include <QAudioSource>
#include <QDir>
#include <QFutureWatcher>
#include <QIODevice>
#include <QObject>
#include <QPointer>
#include <QQueue>

#include <memory>

struct SherpaOnnxOfflineRecognizer;

class Translator : public QObject
{
    Q_OBJECT
    Q_PROPERTY(QString transcript READ transcript NOTIFY changed)
    Q_PROPERTY(QString status MEMBER m_status NOTIFY changed)
    Q_PROPERTY(bool listening READ listening NOTIFY changed)
    Q_PROPERTY(bool processing READ processing NOTIFY changed)

public:
    explicit Translator(const QDir &model);

    QString transcript() const;
    bool listening() const;
    bool processing() const;

    Q_INVOKABLE void start();
    Q_INVOKABLE void stop();

signals:
    void changed();

private:
    using Recognizer = std::shared_ptr<const SherpaOnnxOfflineRecognizer>;

    struct Translation {
        Recognizer recognizer;
        QString text;
        QString error;
    };

    static Recognizer loadRecognizer(const QDir &model);
    static Translation translate(const QDir &model, Recognizer recognizer,
                                 const QByteArray &audio, const QAudioFormat &format);

    void closeMicrophone();
    void resetAudio();
    bool hasSpeech(const char *block, qsizetype bytes) const;
    void acceptAudio(const QByteArray &audio);
    void finishUtterance(bool continuation);
    void translatePending();

    QDir m_model;
    Recognizer m_recognizer;
    QFutureWatcher<Translation> m_translation;
    QAudioFormat m_format;
    QByteArray m_buffer;
    QByteArray m_utterance;
    struct FinalSegment {
        QByteArray audio;
        bool continuation;
    };
    QQueue<FinalSegment> m_finalAudio;
    qsizetype m_previewBytes = 0;
    int m_quietBlocks = 0;
    int m_speechBlocks = 0;
    quint64 m_utteranceId = 0;
    quint64 m_decodingUtterance = 0;
    bool m_decodingFinal = false;
    bool m_decodingContinuation = false;
    bool m_continueLine = false;
    QString m_transcript;
    QString m_draft;
    qsizetype m_lockedWords = 0;
    QString m_status = QStringLiteral("Start listening to see English text.");
    std::unique_ptr<QAudioSource> m_audio;
    QPointer<QIODevice> m_input;
    bool m_listening = false;
    bool m_processing = false;
};
