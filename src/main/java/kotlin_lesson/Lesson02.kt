package kotlin_lesson

import org.bytedeco.javacpp.LongPointer
import org.bytedeco.pytorch.LongArrayRef
import org.bytedeco.pytorch.Scalar
import org.bytedeco.pytorch.TensorVector
import org.bytedeco.pytorch.global.torch

object Lesson02 {
    @JvmStatic
    fun main(args: Array<String>) {
        try {
            /* try to use MKL when available */
            System.setProperty("org.bytedeco.openblas.load", "mkl")

            // 17
            // 创建一个张量
            val tensor_h = torch.arange(Scalar(10)).reshape(5, 2)
            System.out.printf("原始张量 (形状: %s):\n %s\n", tensor_h.sizes(), tensor_h)

            // 沿着维度0分割成3个块
            // 5行 / 3块 -> 大小将是 [2, 2, 1] （前几个块取 ceil(5/3)=2）
            val chunked_tensor = torch.chunk(tensor_h, 3, 0)
            println("分割成3个部分（dim=0）:")
            for (i in 0 until chunked_tensor.size()) {
                val chunk = chunked_tensor.get(i)
                System.out.printf(" 块 %d (形状: %s):\n %s\n", i, chunk.sizes(), chunk)
            }

            println("--------------------------")

            // 创建另一个张量
            val tensor_i = torch.arange(Scalar(12)).reshape(3, 4)
            System.out.printf("\n原始张量 (形状: %s):\n %s\n", tensor_i.sizes(), tensor_i)

            // 沿着维度1分割成2个块
            val chunked_tensor_dim1 = torch.chunk(tensor_i, 2, 1)
            println("分割成2个部分（dim=1）:")
            for (i in 0 until chunked_tensor_dim1.size()) {
                val chunk = chunked_tensor_dim1.get(i)
                System.out.printf(" 块 %d (形状: %s):\n %s\n", i, chunk.sizes(), chunk)
            }

            // 16
            // 创建一个要分割的张量
            val tensor_g = torch.arange(Scalar(12)).reshape(6, 2)
            System.out.printf("原始张量 (形状: %s):\n %s\n", tensor_g.sizes(), tensor_g)

            // 沿着维度0（行）按大小2分割成块
            val split_equal = torch.split(tensor_g, 2, 0)
            println("分割成大小为2的等份（dim=0）:")
            for (i in 0 until split_equal.size()) {
                val chunk = split_equal.get(i)
                System.out.printf(" 块 %d (形状: %s):\n %s\n", i, chunk.sizes(), chunk)
            }

            println("--------------------------")

            // 沿着维度0按大小 [1, 2, 3] 分割成块
            val sizes = LongPointer(1, 2, 3)
            val split_unequal = torch.split(tensor_g, LongArrayRef(sizes), 0)
            println("\n分割成大小不等的块 [1, 2, 3]（dim=0）:")
            for (i in 0 until split_unequal.size()) {
                val chunk = split_unequal.get(i)
                System.out.printf(" 块 %d (形状: %s):\n %s\n", i, chunk.sizes(), chunk)
            }

            println("--------------------------")

            // 沿着维度1（列）进行分割
            val split_dim1 = torch.split(tensor_g, 1, 1)
            println("\n分割成大小为1的等份（dim=1）:")
            for (i in 0 until split_dim1.size()) {
                val chunk = split_dim1.get(i)
                // 使用 squeeze 移除大小为1的维度，以便更清晰地显示
                System.out.printf(" 块 %d (形状: %s):\n %s\n", i, chunk.sizes(), chunk.squeeze())
            }

            // 15
            // 创建两个形状相同的张量
            val tensor_e = torch.arange(Scalar(0), Scalar(6)).reshape(2, 3)
            val tensor_f = torch.arange(Scalar(6), Scalar(12)).reshape(2, 3)
            System.out.printf("Tensor E (Shape: %s):\n %s\n", tensor_e.sizes(), tensor_e)
            System.out.printf("Tensor F (Shape: %s):\n %s\n", tensor_f.sizes(), tensor_f)

            // 沿着新维度0进行堆叠
            val stack_input0 = TensorVector()
            stack_input0.add(tensor_e.to(ScalarType.Int))
            stack_input0.add(tensor_f)
            val stack_dim0 = torch.stack(stack_input0, 0)
            System.out.printf("沿着新维度0堆叠 (形状: %s):\n %s\n", stack_dim0.sizes(), stack_dim0)

            // 沿着新维度1进行堆叠
            val stack_input1 = TensorVector()
            stack_input1.add(tensor_e.to(ScalarType.Int))
            stack_input1.add(tensor_f)
            val stack_dim1 = torch.stack(stack_input1, 1)
            System.out.printf("沿着新维度1堆叠 (形状: %s):\n %s\n", stack_dim1.sizes(), stack_dim1)

            // 沿着新维度2（最后一个维度）进行堆叠
            val stack_input2 = TensorVector()
            stack_input2.add(tensor_e)
            stack_input2.add(tensor_f)
            val stack_dim2 = torch.stack(stack_input2, 2)
            System.out.printf("沿着新维度2堆叠 (形状: %s):\n %s\n", stack_dim2.sizes(), stack_dim2)

            // 14
            // 创建两个张量
            val tensor_a = torch.randn(2, 3)
            val tensor_b = torch.randn(2, 3)
            System.out.printf("Tensor A (Shape: %s):\n %s\n", tensor_a.sizes(), tensor_a)
            System.out.printf("Tensor B (Shape: %s):\n %s\n", tensor_b.sizes(), tensor_b)

            // 沿着维度0（行）进行拼接
            val cat_input0 = TensorVector()
            cat_input0.add(tensor_a)
            cat_input0.add(tensor_b)
            val cat_dim0 = torch.cat(cat_input0, 0)
            System.out.printf("沿着维度0拼接 (形状: %s):\n %s\n", cat_dim0.sizes(), cat_dim0)

            // 沿着维度1（列）进行拼接
            val cat_input1 = TensorVector()
            cat_input1.add(tensor_a)
            cat_input1.add(tensor_b)
            val cat_dim1 = torch.cat(cat_input1, 1)
            System.out.printf("沿着维度1拼接 (形状: %s):\n %s\n", cat_dim1.sizes(), cat_dim1)

            // 3D张量示例
            val tensor_c = torch.randn(1, 2, 3)
            val tensor_d = torch.randn(1, 2, 3)
            // 沿着维度0（批次维度）进行拼接
            val cat_input3d = TensorVector()
            cat_input3d.add(tensor_c)
            cat_input3d.add(tensor_d)
            val cat_3d_dim0 = torch.cat(cat_input3d, 0)
            System.out.printf("\n3D张量沿着维度0拼接 (形状: %s)\n", cat_3d_dim0.sizes())

            // 12
            // 创建一个三维张量（例如，表示通道、高、宽）
            val image_tensor = torch.randn(3, 32, 32)
            System.out.printf("原始形状: %s\n", image_tensor.sizes())

            // 调整为（高，宽，通道）
            val permuted_tensor = image_tensor.permute(1, 2, 0)
            System.out.printf("调整后的形状: %s\n", permuted_tensor.sizes())

            // permute 通常返回一个非连续的视图
            System.out.printf("permuted_tensor 是否连续? %b\n", permuted_tensor.is_contiguous())

            // 调回原状
            val original_again = permuted_tensor.permute(2, 0, 1)
            System.out.printf("调回后的形状: %s\n", original_again.sizes())
            System.out.printf("original_again 是否连续? %b\n", original_again.is_contiguous())

            // 检查存储共享
            System.out.printf("与原始张量共享存储吗? %b\n",
                original_again.storage().data_ptr().address() == image_tensor.storage().data_ptr().address())

            // 13
            // 使调整维度的张量连续
            val contiguous_permuted = permuted_tensor.contiguous()
            System.out.printf("\ncontiguous_permuted 是否连续? %b\n", contiguous_permuted.is_contiguous())

            // 现在可以安全地使用 view()
            val flattened_permuted = contiguous_permuted.view(-1)
            System.out.printf("展平后的形状: %s\n", flattened_permuted.sizes())

            // 10
            // view() 在非连续张量上失败的例子
            val a = torch.arange(Scalar(12)).view(3, 4)
            val b = a.t() // 转置操作会创建一个非连续张量
            System.out.printf("\nb 是否连续? %b\n", b.is_contiguous())

            try {
                val c = b.view(12)
            } catch (e: RuntimeException) {
                System.out.printf("\n尝试 b.view(12) 时出错: %s\n", e.message)
            }

            // 11
            // 在非连续张量 'b' 上使用 reshape()
            System.out.printf("\n原始非连续张量 b:\n %s\n", b)
            System.out.printf("b 的形状: %s\n", b.sizes())
            System.out.printf("b 是否连续? %b\n", b.is_contiguous())

            // 即使 'b' 不连续，reshape 也能工作
            val c = b.reshape(12)
            System.out.printf("\nb.reshape(12) 后的张量 c:\n %s\n", c)
            System.out.printf("c 的形状: %s\n", c.sizes())
            System.out.printf("c 是否连续? %b\n", c.is_contiguous())

            // 检查 'c' 是否与 'b' 共享存储
            System.out.printf("与 b 共享存储吗? %b\n",
                c.storage().data_ptr().address() == b.storage().data_ptr().address())

            // reshape 也可以用 -1 推断维度
            val d = b.reshape(2, -1)
            System.out.printf("\nb.reshape(2, -1) 后的张量 d:\n %s\n", d)
            System.out.printf("d 的形状: %s\n", d.sizes())
            System.out.printf("d 是否连续? %b\n", d.is_contiguous())

            // 09
            // 创建一个连续张量
            val x2 = torch.arange(Scalar(12))
            System.out.printf("原始张量: %s\n", x2)
            System.out.printf("原始形状: %s\n", x2.sizes())
            System.out.printf("是否连续? %b\n", x2.is_contiguous())

            // 使用 view() 重塑
            val y2 = x2.view(3, 4)
            println("\nview(3, 4) 后的张量:")
            println(y2)
            System.out.printf("新形状: %s\n", y2.sizes())
            System.out.printf("与 x2 共享存储吗? %b\n",
                y2.storage().data_ptr().address() == x2.storage().data_ptr().address())
            System.out.printf("y2 是否连续? %b\n", y2.is_contiguous())

            // 尝试另一个视图
            val z = y2.view(2, 6)
            println("\nview(2, 6) 后的张量:")
            println(z)
            System.out.printf("新形状: %s\n", z.sizes())
            System.out.printf("与 x2 共享存储吗? %b\n",
                z.storage().data_ptr().address() == x2.storage().data_ptr().address())
            System.out.printf("z 是否连续? %b\n", z.is_contiguous())

            // 08
            val x = torch.arange(Scalar(10), Scalar(20))
            System.out.printf("原始一维张量: \n %s\n", x)

            // 注意索引2的重复
            val indices = torch.tensor(intArrayOf(0, 4, 2, 2))
            System.out.printf("\n使用索引 %s 选择的元素: \n %s\n", indices, x.index_select(0, indices))

            // 对于二维张量
            val y = torch.arange(Scalar(12)).reshape(3, 4)
            System.out.printf("\n原始二维张量:\n %s\n", y)

            // 选择特定行
            val row_indices = torch.tensor(intArrayOf(0, 2))
            val selected_rows = y.index_select(0, row_indices)
            System.out.printf("\n使用索引 %s 选择的行:\n %s\n", row_indices, selected_rows)

            // 选择特定列
            val col_indices = torch.tensor(intArrayOf(1, 3))
            val selected_cols = y.index_select(1, col_indices)
            System.out.printf("\n使用索引 %s 选择的列:\n %s\n", col_indices, selected_cols)

            // 01
            val x_1d = torch.tensor(intArrayOf(10, 11, 12, 13, 14))
            System.out.printf("原始一维张量:\n %s\n", x_1d)

            // 访问第一个元素
            val first_element = x_1d.get(0)
            System.out.printf("\n第一个元素 (x_1d(0)): %s, 类型: %s\n", first_element, first_element.dtype())

            // 访问最后一个元素
            val last_element = x_1d.get(x_1d.size(0) - 1)
            System.out.printf("最后一个元素 (x_1d(-1)): %s, 类型: %s\n", last_element, last_element.dtype())

            // 修改一个元素
            x_1d.set(LongPointer(1), 110)
            System.out.printf("\n修改后的张量:\n %s\n", x_1d)

            // 02
            val x_2d = torch.tensor(arrayOf(intArrayOf(1, 2, 3), intArrayOf(4, 5, 6), intArrayOf(7, 8, 9)))
            System.out.printf("原始二维张量:\n %s\n", x_2d)

            // 访问第0行第1列的元素
            val element_0_1 = x_2d.get(LongPointer(0), LongPointer(1))
            System.out.printf("\n在 [0, 1] 的元素: %s, 类型: %s\n", element_0_1, element_0_1.dtype())

            // 访问整个第一行 (索引0)
            val first_row = x_2d.get(LongPointer(0), null)
            System.out.printf("\n第一行 (x_2d(0)): %s, 类型: %s\n", first_row, first_row.dtype())

            // 访问整个第二列 (索引1)
            val second_col = x_2d.get(null, LongPointer(1))
            System.out.printf("第二列 (x_2d(*, 1)): %s, 类型: %s\n", second_col, second_col.dtype())

            // 修改一个元素
            x_2d.set(LongPointer(1), LongPointer(1), 55)
            System.out.printf("\n修改后的二维张量:\n %s\n", x_2d)

            // 03
            val y_1d = torch.arange(Scalar(10))
            System.out.printf("原始一维张量: %s\n", y_1d)

            // 选择从索引2开始到（不包含）索引5的元素
            val slice1 = y_1d.slice(0, 2, 5, 1)
            System.out.printf("\n切片 y_1d(2 until 5): %s\n", slice1)

            // 选择从开头到索引4的元素
            val slice2 = y_1d.slice(0, 0, 4, 1)
            System.out.printf("切片 y_1d(0 until 4): %s\n", slice2)

            // 选择从索引6到末尾的元素
            val slice3 = y_1d.slice(0, 6, y_1d.size(0), 1)
            System.out.printf("切片 y_1d(6 until y_1d.size(0)): %s\n", slice3)

            // 选择每隔一个的元素
            val slice41 = y_1d.slice(0, 0, y_1d.size(0), 2)
            System.out.printf("切片 y_1d(0 until y_1d.size(0) by 2): %s\n", slice41)

            // 选择从索引1到7的元素
            val slice52 = y_1d.slice(0, 1, 8, 1)
            System.out.printf("切片 y_1d(1 until 8 by 2): %s\n", slice52)

            // 04
            val x_2d2 = torch.tensor(arrayOf(intArrayOf(0, 1, 2, 3), intArrayOf(4, 5, 6, 7), intArrayOf(8, 9, 10, 11)))
            System.out.printf("原始二维张量:\n %s\n", x_2d2)

            // 选择前两行以及第1和第2列
            val sub_tensor1 = x_2d2.slice(0, 0, 2, 1).slice(1, 1, 3, 1)
            System.out.printf("\n切片 x_2d2(0 until 2, 1 until 3):\n %s\n", sub_tensor1)

            // 选择所有行，但只选择最后两列
            val sub_tensor2 = x_2d2.slice(1, -2, x_2d2.size(1), 1)
            System.out.printf("\n切片 x_2d2(*, -2 until x_2d2.size(1)):\n %s\n", sub_tensor2)

            // 选择第一行，从第1列到末尾
            val sub_tensor3 = x_2d2.get(LongPointer(0), null).slice(0, 1, x_2d2.size(1), 1)
            System.out.printf("\n切片 x_2d2(0, 1 until x_2d2.size(1)):\n %s\n", sub_tensor3)

            // 选择第0行和第2行（使用步长），所有列
            val sub_tensor41 = x_2d2.slice(0, 0, x_2d2.size(0), 2)
            System.out.printf("\n切片 x_2d2(0 until x_2d2.size(0) by 2, *):\n %s\n", sub_tensor41)

            // 05
            System.out.printf("修改切片前的原始 x_2d:\n %s\n", x_2d2)

            // 获取一个切片
            val sub_tensor = x_2d2.slice(0, 0, 2, 1).slice(1, 1, 3, 1)

            // 修改切片
            sub_tensor.set(LongPointer(0), LongPointer(0), 101)

            System.out.printf("\n修改后的切片:\n %s\n", sub_tensor)
            System.out.printf("\n修改切片后的原始 x_2d2:\n %s\n", x_2d2)

            // 06
            // 创建一个张量
            val data = torch.tensor(arrayOf(intArrayOf(1, 2), intArrayOf(3, 4), intArrayOf(5, 6)))
            System.out.printf("原始数据张量:\n %s\n", data)

            // 创建一个布尔遮罩 (例如，选择大于3的元素)
            val mask = torch.gt(data, 3)
            System.out.printf("\n布尔遮罩 (data > 3):\n %s\n", mask)

            // 应用遮罩
            val selected_elements = data.masked_select(mask)
            System.out.printf("\n通过遮罩选择的元素:\n %s\n", selected_elements)
            System.out.printf("所选元素的形状: %s\n", selected_elements.sizes())

            // 根据条件修改元素
            val index = torch.le(data, 3)
            System.out.printf("\n将小于等于3的元素为零后的数据索引 mask :\n %s\n", data)
            data.masked_fill_(index, 0)
            System.out.printf("\n将小于等于3的元素设置为零后的数据 更新后 :\n %s\n", data)

            // 07
            val row_mask = torch.gt(data.get(null, LongPointer(0)), 2)
            System.out.printf("\n行遮罩 (data[:, 0] > 2): %s\n", row_mask)

            // 使用掩码选择行
            val selected_rows2 = data.masked_select(row_mask)
            System.out.printf("\n第一列大于2的行:\n %s\n", selected_rows2)

        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}