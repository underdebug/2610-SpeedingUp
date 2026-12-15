import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

ApplicationWindow {
    id: window
    required property var translator

    width: 640
    height: 420
    minimumWidth: 340
    minimumHeight: 260
    visible: true
    title: qsTr("Audio Translator")

    ColumnLayout {
        anchors.top: parent.top
        anchors.bottom: parent.bottom
        anchors.horizontalCenter: parent.horizontalCenter
        anchors.margins: 24
        width: Math.min(parent.width - 48, 680)
        spacing: 12

        Label {
            text: qsTr("English transcript")
            font.pixelSize: 24
        }

        Flickable {
            id: transcriptView
            clip: true
            contentWidth: width
            contentHeight: Math.max(height, transcriptText.contentHeight
                                    + transcriptText.topPadding + transcriptText.bottomPadding)
            flickableDirection: Flickable.VerticalFlick
            Layout.fillWidth: true
            Layout.fillHeight: true
            ScrollBar.vertical: ScrollBar {}

            TextArea {
                id: transcriptText
                width: transcriptView.contentWidth
                height: transcriptView.contentHeight
                readOnly: true
                selectByMouse: true
                font.family: "serif"
                font.pixelSize: 18
                rightPadding: 16
                wrapMode: TextEdit.Wrap
                textFormat: TextEdit.PlainText
                text: window.translator.transcript
                onTextChanged: {
                    if (!activeFocus) {
                        cursorPosition = length
                        Qt.callLater(() => {
                            transcriptView.contentY = Math.max(0, transcriptView.contentHeight - transcriptView.height)
                        })
                    }
                }
                Accessible.name: qsTr("English transcript")
            }
        }

        Label {
            Layout.fillWidth: true
            wrapMode: Text.Wrap
            text: window.translator.status
        }

        Button {
            text: window.translator.listening ? qsTr("Stop listening") : qsTr("Start listening")
            enabled: window.translator.listening || !window.translator.processing
            onClicked: window.translator.listening ? window.translator.stop() : window.translator.start()
        }
    }
}
