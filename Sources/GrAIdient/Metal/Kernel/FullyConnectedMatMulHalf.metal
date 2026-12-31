//
// FullyConnectedMatMul.metal
// GrAIdient
//
// Backward kernels of the dense layers on top of `matmul2d` (Metal Performance
// Primitives), compiled for Metal 4 (macOS 26) only. The forward is the one of
// `FullyConnectedSeqMatMul` with a sequence of 1.
//

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

using MatrixHalf = tensor<device half, dextents<int, 2>, tensor_inline>;

///
/// C = A B or C += A B, one 64 x 64 tile of C per threadgroup of
/// 4 SIMD-groups. `transposeLeft` computes with the transpose of A.
///
/// Tensor extents are listed innermost first, see `flSeqMatMulForward`.
///
template <bool transposeLeft, matmul2d_descriptor::mode mode>
void flMatMulTileHalf(
    thread MatrixHalf & A,
    thread MatrixHalf & B,
    thread MatrixHalf & C,
    uint2 tile)
{
    constexpr int size = 64;
    constexpr auto descriptor = matmul2d_descriptor(
        size, size, static_cast<int>(dynamic_extent),
        transposeLeft, false, false, mode);
    matmul2d<descriptor, execution_simdgroups<4>> op;
    
    int row = tile.y * size;
    int column = tile.x * size;
    auto tileA = transposeLeft ? A.slice(row, 0) : A.slice(0, row);
    // B is stored as (K, N) in both products.
    auto tileB = B.slice(column, 0);
    auto tileC = C.slice(column, row);
    op.run(tileA, tileB, tileC);
}

///
/// dX = dY W, added to dX unless it is dirty.
///
kernel void flMatMulBackwardHalf(
    device half * delta,
    device half * weights,
    constant uint & nbNeurons,
    constant uint & nbNeuronsPrev,
    constant uint & nbRows,
    constant uint & dirty,
    device half * deltaPrev,
    uint2 tile [[ threadgroup_position_in_grid ]])
{
    int rows = nbRows;
    int columns = nbNeuronsPrev;
    int interior = nbNeurons;
    
    MatrixHalf D(delta, dextents<int, 2>(interior, rows));
    MatrixHalf W(weights, dextents<int, 2>(columns, interior));
    MatrixHalf dX(deltaPrev, dextents<int, 2>(columns, rows));
    
    if (dirty)
    {
        flMatMulTileHalf<false, matmul2d_descriptor::mode::multiply>(
            D, W, dX, tile);
    }
    else
    {
        flMatMulTileHalf<false, matmul2d_descriptor::mode::multiply_accumulate>(
            D, W, dX, tile);
    }
}

///
/// dW = dY^T X, summed over the rows, added to dW when accumulating.
///
kernel void flMatMulBatchDerWeightsHalf(
    device half * outsPrev,
    device half * delta,
    constant uint & nbNeurons,
    constant uint & nbNeuronsPrev,
    constant uint & nbRows,
    constant uint & accumulate,
    device half * grads,
    uint2 tile [[ threadgroup_position_in_grid ]])
{
    int rows = nbNeurons;
    int columns = nbNeuronsPrev;
    int interior = nbRows;
    
    MatrixHalf D(delta, dextents<int, 2>(rows, interior));
    MatrixHalf X(outsPrev, dextents<int, 2>(columns, interior));
    MatrixHalf dW(grads, dextents<int, 2>(columns, rows));
    
    if (accumulate)
    {
        flMatMulTileHalf<true, matmul2d_descriptor::mode::multiply_accumulate>(
            D, X, dW, tile);
    }
    else
    {
        flMatMulTileHalf<true, matmul2d_descriptor::mode::multiply>(
            D, X, dW, tile);
    }
}
