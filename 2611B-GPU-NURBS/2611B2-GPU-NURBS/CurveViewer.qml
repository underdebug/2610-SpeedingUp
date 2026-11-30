import QtQuick
import QtQuick.Controls
import QtQuick.Layouts
import QtQuick.Shapes
import QtQuick.Window

Window {
    id: viewer
    required property var curveModel
    required property var typeNames
    required property var initialView
    property var activeView: initialView
    property var result: initialView.result
    property var savedViews: ({})
    readonly property bool surfaceMode: activeView.surface
    readonly property bool loopCurve: activeView.periodicCurve
    property string errorMessage: ""

    width: 1000
    height: 610
    minimumWidth: 680
    minimumHeight: 470
    title: "NURBS · " + activeView.label
    color: "#111b26"

    function updateCurve() {
        const next = curveModel.Interpolate(input.text, loopCurve)
        errorMessage = next.error || ""
        if (!errorMessage)
            result = next
    }

    function selectType(index) {
        if (index === activeView.index)
            return

        const saved = savedViews[index]
        const next = saved ? saved.view : curveModel.SelectType(index)
        errorMessage = next.error || ""
        if (errorMessage) {
            typePicker.currentIndex = activeView.index
            return
        }

        savedViews[activeView.index] = { view: activeView, result, text: input.text }
        activeView = next
        result = saved ? saved.result : next.result
        input.text = saved ? saved.text : next.inputText
    }

    RowLayout {
        anchors.fill: parent
        anchors.margins: 24
        spacing: 24

        ColumnLayout {
            visible: !viewer.surfaceMode
            Layout.preferredWidth: 220
            Layout.maximumWidth: 240
            Layout.fillHeight: true
            spacing: 12

            Label {
                text: "Value points"
                color: "#f2f6fa"
                font.pixelSize: 22
            }

            Label {
                Layout.fillWidth: true
                text: viewer.loopCurve
                    ? "Enter 10 X, Y pairs around the loop. Enter the first point only once."
                    : "Enter 10 X, Y pairs in curve order, one point per line."
                wrapMode: Text.WordWrap
                color: "#b4c5d3"
            }

            ScrollView {
                Layout.fillWidth: true
                Layout.fillHeight: true
                clip: true

                TextArea {
                    id: input
                    text: viewer.initialView.inputText
                    selectByMouse: true
                    color: "#f2f6fa"
                    font.family: "monospace"
                    font.pixelSize: 15
                    padding: 12
                    background: Rectangle {
                        color: "#182634"
                        border.color: "#334858"
                        radius: 6
                    }
                }
            }

            Button {
                Layout.fillWidth: true
                text: "Interpolate"
                onClicked: viewer.updateCurve()
            }

        }

        ColumnLayout {
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 12

            RowLayout {
                Layout.fillWidth: true

                Label {
                    Layout.fillWidth: true
                    text: viewer.activeView.label
                    color: "#f2f6fa"
                    font.pixelSize: 22
                }

                ComboBox {
                    id: typePicker
                    model: viewer.typeNames
                    currentIndex: viewer.activeView.index
                    Accessible.name: "NURBS type"
                    onActivated: index => viewer.selectType(index)
                }
            }

            Label {
                Layout.fillWidth: true
                visible: text.length > 0
                text: viewer.errorMessage
                wrapMode: Text.WordWrap
                color: "#ffaeaa"
            }

            Rectangle {
                id: plot
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "#182634"
                border.color: "#334858"
                radius: 6

                readonly property var bounds: plotBounds()
                readonly property var valuePath: project(viewer.result.values)
                readonly property var controlPath: project(viewer.result.controls)
                readonly property var samplePath: viewer.surfaceMode
                                                  ? [] : project(viewer.result.samples)

                function plotBounds() {
                    const samples = viewer.result.samples
                    const controls = viewer.result.controls
                    let magnitude = 0
                    for (const points of [samples, controls]) {
                        for (let i = 0; i < points.length; ++i) {
                            const point = points[i]
                            magnitude = Math.max(magnitude, Math.abs(point.x), Math.abs(point.y))
                        }
                    }
                    magnitude = magnitude || 1

                    let minX = Infinity, minY = Infinity
                    let maxX = -Infinity, maxY = -Infinity
                    for (const points of [samples, controls]) {
                        for (let i = 0; i < points.length; ++i) {
                            const x = points[i].x / magnitude
                            const y = points[i].y / magnitude
                            minX = Math.min(minX, x)
                            minY = Math.min(minY, y)
                            maxX = Math.max(maxX, x)
                            maxY = Math.max(maxY, y)
                        }
                    }
                    return { minX, minY, maxX, maxY, magnitude }
                }

                function project(points) {
                    if (!points.length)
                        return []

                    const area = bounds
                    const padding = 24
                    const spanX = area.maxX - area.minX
                    const spanY = area.maxY - area.minY
                    const usableWidth = Math.max(0, width - 2 * padding)
                    const usableHeight = Math.max(0, height - 2 * padding)
                    const scale = Math.min(spanX > 0 ? usableWidth / spanX : Infinity,
                                           spanY > 0 ? usableHeight / spanY : Infinity)
                    const usableScale = isFinite(scale) ? scale : 1
                    const centerX = (area.minX + area.maxX) / 2
                    const centerY = (area.minY + area.maxY) / 2
                    const path = []
                    for (let i = 0; i < points.length; ++i) {
                        const x = width / 2 + (points[i].x / area.magnitude - centerX) * usableScale
                        const y = height / 2 - (points[i].y / area.magnitude - centerY) * usableScale
                        path.push(Qt.point(x, y))
                    }
                    return path
                }

                Shape {
                    anchors.fill: parent

                    ShapePath {
                        strokeColor: "#be9277"
                        strokeWidth: 1.5
                        strokeStyle: ShapePath.DashLine
                        fillColor: "transparent"
                        PathPolyline {
                            path: viewer.loopCurve && plot.controlPath.length > 0
                                ? plot.controlPath.concat([plot.controlPath[0]])
                                : plot.controlPath
                        }
                    }

                    ShapePath {
                        strokeColor: "#58c9db"
                        strokeWidth: 2.5
                        capStyle: ShapePath.RoundCap
                        joinStyle: ShapePath.RoundJoin
                        fillColor: "transparent"
                        PathPolyline { path: plot.samplePath }
                    }
                }

                Repeater {
                    model: (viewer.result.surfacePaths || []).map(path => plot.project(path))
                    delegate: Shape {
                        required property var modelData
                        id: wire
                        anchors.fill: parent

                        ShapePath {
                            strokeColor: "#58c9db"
                            strokeWidth: 1.4
                            fillColor: "transparent"
                            PathPolyline { path: wire.modelData }
                        }
                    }
                }

                Repeater {
                    model: plot.controlPath.map((position, index) => ({
                        position: position, coordinate: viewer.result.controls[index]
                    }))
                    delegate: Rectangle {
                        required property int index
                        required property var modelData
                        x: modelData.position.x - width / 2
                        y: modelData.position.y - height / 2
                        width: 12
                        height: 12
                        color: "#182634"
                        border.color: "#f1af86"
                        border.width: 2

                        HoverHandler { id: controlHover }
                        ToolTip.visible: controlHover.hovered
                        ToolTip.text: {
                            const point = modelData.coordinate
                            return "Control " + (index + 1) + " (" +
                                   point.x.toPrecision(8) + ", " + point.y.toPrecision(8) + ")"
                        }
                    }
                }

                Repeater {
                    model: plot.valuePath
                    delegate: Rectangle {
                        required property point modelData
                        x: modelData.x - width / 2
                        y: modelData.y - height / 2
                        width: 7
                        height: width
                        radius: width / 2
                        color: "#e0faff"
                    }
                }
            }

            RowLayout {
                visible: !viewer.surfaceMode
                spacing: 18

                Label { text: "● Value points"; color: "#e0faff" }
                Label { text: "□ Control points"; color: "#f1af86" }
                Label { text: "━ Curve"; color: "#58c9db" }
            }

            Label {
                visible: viewer.surfaceMode
                text: "━ Surface wireframe"
                color: "#58c9db"
            }

            Label {
                text: viewer.result.evaluator ? "Vulkan rendering  ·  " + viewer.result.evaluator : ""
                color: "#b4c5d3"
            }
        }
    }
}
