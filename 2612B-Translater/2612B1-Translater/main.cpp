#include <QGuiApplication>
#include <QQmlApplicationEngine>

#include "Translator.h"

int main(int argc, char *argv[])
{
    QGuiApplication app(argc, argv);
    Translator translator(QDir(qEnvironmentVariable("WHISPER_MODEL_DIR",
                                                   "models/sherpa-onnx-whisper-tiny")));
    QQmlApplicationEngine engine;
    engine.setInitialProperties({{QStringLiteral("translator"), QVariant::fromValue(&translator)}});
    engine.loadFromModule("AudioTranslator", "Main");
    if (engine.rootObjects().isEmpty())
        return 1;
    return app.exec();
}
