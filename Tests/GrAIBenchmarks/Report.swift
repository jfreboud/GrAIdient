//
// Report.swift
// GrAIBenchmarks
//

import Foundation
import Metal
import GrAIdient

private func shell(_ command: String) -> String
{
    let process = Process()
    let pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: "/bin/sh")
    process.arguments = ["-c", command]
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    guard (try? process.run()) != nil else
    {
        return "unknown"
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    let output = String(data: data, encoding: .utf8) ?? ""
    return output.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Wait for every command previously committed to the queue.
func synchronize()
{
    let command = MetalKernel.get.getQueue(deviceID: 0).makeCommandBuffer()!
    command.commit()
    command.waitUntilCompleted()
}

/// Lines which describe the conditions of a measure.
func environment() -> [String]
{
    let device = MetalKernel.get.getDevice(deviceID: 0)
    let system = ProcessInfo.processInfo.operatingSystemVersionString
    let commit = shell("git rev-parse --short HEAD")
    let modified = shell("git status --porcelain").isEmpty ?
        "" : " (modified)"
    var matrixUnits = false
    if #available(macOS 26.0, *)
    {
        matrixUnits = device.supportsFamily(.apple10)
    }

    return [
        "- GPU: \(device.name), Apple10 family (matrix units): \(matrixUnits)",
        "- macOS: \(system)",
        "- Commit: \(commit)\(modified)",
        "- Power: \(shell("pmset -g batt | head -1"))",
        "- Date: \(ISO8601DateFormatter().string(from: Date()))"
    ]
}

/// Save the report in `<prefix>-<gpu>.md`.
func save(_ report: [String], prefix: String) throws
{
    let device = MetalKernel.get.getDevice(deviceID: 0)
    let path = prefix + "-" +
        device.name.replacingOccurrences(of: " ", with: "-") + ".md"
    try (report.joined(separator: "\n") + "\n")
        .write(toFile: path, atomically: true, encoding: .utf8)
    print("Saved to \(path).")
}
