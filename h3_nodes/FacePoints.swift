import Foundation
import Vision
import CoreML
import CoreGraphics

guard CommandLine.arguments.count == 3,
      let width = Int(CommandLine.arguments[1]), let height = Int(CommandLine.arguments[2]) else {
    fatalError("Expected frame width and height")
}
let input = FileHandle.standardInput
let space = CGColorSpaceCreateDeviceRGB()
guard width > 0, height > 0, width <= 4096, height <= 4096 else { fatalError("Invalid input size") }
let bytesPerFrame = width * height * 4
let imageSize = CGSize(width: width, height: height)
func coordinates(_ region: VNFaceLandmarkRegion2D?) -> [[Double]] {
    guard let region else { return [] }
    return region.pointsInImage(imageSize: imageSize).map { p in
        [Double(p.x), Double(height) - Double(p.y)]
    }
}
func detect(_ frame: Data, _ index: Int) throws {
    guard let provider = CGDataProvider(data: frame as CFData),
          let image = CGImage(width: width, height: height,
                              bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: width*4, space: space,
                              bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                              provider: provider, decode: nil, shouldInterpolate: false,
                              intent: .defaultIntent) else { fatalError("Could not read RGBA frame") }
    let request = VNDetectFaceLandmarksRequest()
    if #available(macOS 14, *) {
        if let cpu = try request.supportedComputeStageDevices[.main]?.first(where: { device in
            if case .cpu = device { return true }
            return false
        }) {
            request.setComputeDevice(cpu, for: .main)
        }
    } else {
        request.usesCPUOnly = true
    }
    try VNImageRequestHandler(cgImage: image, orientation: .up).perform([request])
    let candidates = request.results ?? []
    let faces: [[String: Any]] = candidates.map { face in
        let bb = face.boundingBox
        let box = [bb.minX*Double(width), (1-bb.maxY)*Double(height),
                   bb.width*Double(width), bb.height*Double(height)]
        let p = face.landmarks
        return ["box": box, "confidence": face.confidence,
                "left": coordinates(p?.leftEye), "right": coordinates(p?.rightEye),
                "mouth": coordinates(p?.outerLips), "nose": coordinates(p?.nose),
                "contour": coordinates(p?.faceContour), "leftBrow": coordinates(p?.leftEyebrow),
                "rightBrow": coordinates(p?.rightEyebrow), "roll":face.roll?.doubleValue ?? 0,
                "pitch":face.pitch?.doubleValue ?? 0, "yaw":face.yaw?.doubleValue ?? 0]
    }
    let obj: [String: Any] = ["index": index, "faces": faces]
    let data = try JSONSerialization.data(withJSONObject: obj)
    print(String(decoding: data, as: UTF8.self))
}

var index = 0
while true {
    let frame = input.readData(ofLength: bytesPerFrame)
    if frame.isEmpty { break }
    guard frame.count == bytesPerFrame else { fatalError("Short raw frame") }
    try autoreleasepool { try detect(frame, index) }
    index += 1
}
