//
// FullyConnectedSeqMatMul.metal
// GrAIdient
//
// Kernels on top of `matmul2d` (Metal Performance Primitives), compiled for
// Metal 4 (macOS 26) only.
//

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

///
/// Y = X W^T + b, one 64 x 64 tile of Y per threadgroup of 4 SIMD-groups.
///
/// Tensor extents are listed innermost first: a row-major matrix of shape
/// (rows, columns) is a tensor of extents (columns, rows). Slices are clamped
/// to these extents, so that tiles on the edges are smaller.
///
kernel void flSeqMatMulForwardFloat(
    device float * outsPrev,
    device float * weights,
    const device float * biases,
    constant uint & nbNeurons,
    constant uint & nbNeuronsPrev,
    constant uint & nbBatch,
    constant uint & sequence,
    device float * outs,
    uint2 tile [[ threadgroup_position_in_grid ]],
    uint2 thread_id [[ thread_position_in_threadgroup ]],
    uint2 nbThreads [[ threads_per_threadgroup ]])
{
    constexpr int size = 64;
    int rows = nbBatch * sequence;
    int columns = nbNeurons;
    int interior = nbNeuronsPrev;
    
    using Matrix = tensor<device float, dextents<int, 2>, tensor_inline>;
    Matrix X(outsPrev, dextents<int, 2>(interior, rows));
    Matrix W(weights, dextents<int, 2>(interior, columns));
    Matrix Y(outs, dextents<int, 2>(columns, rows));
    
    constexpr auto descriptor = matmul2d_descriptor(
        size, size, static_cast<int>(dynamic_extent), false, true);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    
    int row = tile.y * size;
    int column = tile.x * size;
    auto tileX = X.slice(0, row);
    auto tileW = W.slice(0, column);
    auto tileY = Y.slice(column, row);
    op.run(tileX, tileW, tileY);
    
    // Add the biases to the tile once all the threads have written it.
    threadgroup_barrier(mem_flags::mem_device);
    
    int height = min(size, rows - row);
    int width = min(size, columns - column);
    for (int i=thread_id.x; i<height*width; i+=nbThreads.x)
    {
        int depth = column + i % width;
        int offset = depth + columns * (row + i / width);
        outs[offset] += biases[depth];
    }
}
