//
// MetalBufferTests.swift
// GrAITests
//

import Metal
import XCTest
import GrAIdient

/// Test the memory management of Metal buffers.
final class MetalBufferTests: XCTestCase
{
    ///
    /// Releasing a shared buffer while a command still has to write into it
    /// must not give its memory back to the system: the GPU would then write
    /// into whatever got allocated there next.
    ///
    /// Scenario (this is what made GrAIl's test suite crash randomly):
    /// 1. the GPU queue is blocked, so a write command stays pending,
    /// 2. the buffer targeted by this command is released on the CPU side,
    /// 3. many buffers of the same size are allocated: without the fix, one of
    ///    them reuses the freed memory,
    /// 4. the queue is unblocked: the pending write runs,
    /// 5. no allocated buffer must have been touched by that write.
    ///
    func testSharedMemoryOutlivesPendingCommands() throws
    {
        let nbElems = 1536
        let byteLength = nbElems * MemoryLayout<Float>.size

        let device = MetalKernel.get.getDevice(deviceID: 0)
        let queue = MetalKernel.get.getQueue(deviceID: 0)
        let gate = device.makeSharedEvent()!

        // 1. Block the queue: commands committed after this one cannot start
        // until `gate` reaches 1, which we trigger ourselves at step 4.
        let blocker = queue.makeCommandBuffer()!
        blocker.encodeWaitForEvent(gate, value: 1)
        blocker.commit()

        let writer = queue.makeCommandBuffer()!
        // 2. The buffer only lives inside this block: the CPU side releases it
        // as soon as the block ends, while `writer` has not run yet.
        autoreleasepool
        {
            let buffer = MetalSharedBuffer<Float>(nbElems, deviceID: 0)

            // The write: fill the whole buffer with 0xFF bytes. `buffer.metal`
            // creates the GPU resource, which the command then retains.
            let encoder = writer.makeBlitCommandEncoder()!
            encoder.fill(buffer: buffer.metal, range: 0..<byteLength, value: 0xFF)
            encoder.endEncoding()
            writer.commit()
        }

        // 3. The buffer is released but the write is still pending. Allocations
        // of the same size (all zeroed at creation) must not receive its memory.
        let others = (0..<64).map
        {
            _ in MetalSharedBuffer<Float>(nbElems, deviceID: 0)
        }

        // 4. Unblock the queue and wait for the write to be done.
        gate.signaledValue = 1
        writer.waitUntilCompleted()
        XCTAssertEqual(writer.status, .completed)

        // 5. Every buffer must still be all zeros. Before the fix, one of them
        // sat on the released memory and contained 0xFF bytes.
        for other in others
        {
            XCTAssert(other.buffer.allSatisfy { $0.bitPattern == 0 })
        }
    }
}
