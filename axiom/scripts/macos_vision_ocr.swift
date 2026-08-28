import AppKit
import Foundation
import Vision

func emit(_ payload: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: []),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    }
}

if CommandLine.arguments.count < 2 {
    emit(["ok": false, "error": "usage: swift macos_vision_ocr.swift image.png [image2.png ...]"])
    exit(2)
}

for path in CommandLine.arguments.dropFirst() {
    autoreleasepool {
        guard let image = NSImage(contentsOfFile: path) else {
            emit(["image_path": path, "ok": false, "error": "failed_to_load_image"])
            return
        }
        var rect = NSRect(origin: .zero, size: image.size)
        guard let cgImage = image.cgImage(forProposedRect: &rect, context: nil, hints: nil) else {
            emit(["image_path": path, "ok": false, "error": "failed_to_make_cgimage"])
            return
        }

        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = true
        request.recognitionLanguages = ["en-US"]

        let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
        do {
            try handler.perform([request])
            let lines = request.results?.compactMap { observation in
                observation.topCandidates(1).first?.string
            } ?? []
            emit([
                "image_path": path,
                "ok": true,
                "line_count": lines.count,
                "text": lines.joined(separator: "\n")
            ])
        } catch {
            emit(["image_path": path, "ok": false, "error": String(describing: error)])
        }
    }
}
