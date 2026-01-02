import org.bytedeco.javacpp.*
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch.*

org.bytedeco.pytorch.global.torch.*

object Lesson02_2 {
    @JvmStatic
    fun main(args: Array<String>) {
        // 48. 设备管理与张量移动
        val device6 = Device(if (cuda_is_available()) DeviceType.CUDA else DeviceType.CPU)
        val cpu_tensor_a = torch.randn(LongArrayRef(LongPointer(2L, 2L)))
        println("\n张量在CPU上: ${cpu_tensor_a.device()}\n ${cpu_tensor_a}")

        val device_tensor = cpu_tensor_a.to(device6, ScalarType.Float)
        println("\n张量已移动到 ${device_tensor.device()}:\n ${device_tensor}")

        val cpu_tensor_again = device_tensor.to(Device(DeviceType.CPU), ScalarType.Float)
        println("\n张量已移回CPU: ${cpu_tensor_again.device()}\n ${cpu_tensor_again}")

        if (!device_tensor.device().equals(cpu_tensor_a.device())) {
            println("\n在不同设备上的张量相加会导致错误。")
            val result_on_device = device_tensor.add(device_tensor)
            println("在 ${result_on_device.device()} 上的操作结果:\n ${result_on_device}")
        } else {
            println("\n两个张量都在CPU上，相加没问题。")
            val result_on_cpu = cpu_tensor_a.add(cpu_tensor_again)
            println("在 ${result_on_cpu.device()} 上的操作结果:\n ${result_on_cpu}")
        }

        // 47. 浮点张量转换为int32
        val floatData1 = FloatPointer(1.1f, 2.7f, 3.5f, 4.9f)
        val float_tensor_orig = torch.tensor(FloatArrayRef(floatData1, FloatPointer(4)))
        println("\n原始浮点张量: ${float_tensor_orig}")
        println("数据类型: ${float_tensor_orig.dtype()}")

        val int_tensor_cast = float_tensor_orig.to(ScalarType.Int)
        println("\n转换为整数张量: ${int_tensor_cast}")
        println("数据类型: ${int_tensor_cast.dtype()}")

        // 46. 整数张量转换为float32
        val intData1 = LongPointer(1L, 2L, 3L, 4L)
        val int_tensor2 = torch.tensor(LongArrayRef(intData1, LongPointer(4)))
        println("\n整数张量:${int_tensor2}")
        println("数据类型:${int_tensor2.dtype()}")

        val float_tensor2 = int_tensor2.to(ScalarType.Float)
        println("\n转换为浮点张量: ${float_tensor2}")
        println("数据类型:${float_tensor2.dtype()}")

        // 45. 广播加法 - 矩阵+列向量
        val matrixData2 = LongPointer(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L)
        val matrix2 = torch.tensor(LongArrayRef(matrixData2, LongPointer(3L, 3L)))
        val colVectorData = LongPointer(100L, 200L, 300L)
        val col_vector = torch.tensor(LongArrayRef(colVectorData, LongPointer(3L, 1L)))
        println("\n矩阵（3x3）:\n ${matrix2}")
        println("列向量（3x1）:\n ${col_vector}")

        val result_col = matrix2.add(col_vector)
        println("\n矩阵 + 列向量（广播）:\n ${result_col}")

        // 44. 广播加法 - 矩阵+行向量
        val rowVectorData = LongPointer(10L, 20L, 30L)
        val row_vector = torch.tensor(LongArrayRef(rowVectorData, LongPointer(1L, 3L)))
        println("\n矩阵（3x3）:\n ${matrix2}")
        println("行向量（1x3）:\n ${row_vector}")

        val result = matrix2.add(row_vector)
        println("\n矩阵 + 行向量（广播）:\n ${result}")

        // 43. 张量拆分
        val tensor_to_split = torch.arange(Scalar(24L)).reshape(LongArrayRef(LongPointer(6L, 4L)))
        println("\n待拆分张量（6x4）:\n ${tensor_to_split}")

        val chunks = chunk(tensor_to_split, 3, 0)
        println("\n拆分为3个部分:")
        for (i in 0 until chunks.size()) {
            println("部分 ${i}（形状 ${chunks[i].sizes()}）:\n ${chunks[i]}")
        }

        // 40-42. 张量连接与堆叠
        val tensorAData = LongPointer(1L, 2L, 3L, 4L, 5L, 6L)
        val tensorBData = LongPointer(7L, 8L, 9L, 10L, 11L, 12L)
        val tensor_a1 = torch.tensor(LongArrayRef(tensorAData, LongPointer(2L, 3L)))
        val tensor_b1 = torch.tensor(LongArrayRef(tensorBData, LongPointer(2L, 3L)))
        println("\n张量A:\n ${tensor_a1}")
        println("张量B:\n ${tensor_b1}")

        val catTensors = TensorVector(tensor_a1, tensor_b1)
        val concatenated_rows = cat(catTensors, 0)
        println("\n沿行连接（dim=0）:\n ${concatenated_rows}")
        println("形状: ${concatenated_rows.sizes()}")

        val concatenated_cols = cat(catTensors, 1)
        println("\n沿列连接（dim=1）:\n ${concatenated_cols}")
        println("形状: ${concatenated_cols.sizes()}")

        val stacked_tensor = stack(catTensors, 0)
        println("\n堆叠的张量（dim=0）:\n ${stacked_tensor}")
        println("形状: ${stacked_tensor.sizes()}")

        val stacked_tensor_dim1 = stack(catTensors, 1)
        println("\n堆叠的张量（dim=1）:\n ${stacked_tensor_dim1}")
        println("形状: ${stacked_tensor_dim1.sizes()}")

        // 38-39. 张量变形与维度置换
        val tensor_1d = torch.arange(Scalar(12L))
        println("\n原始一维张量:\n ${tensor_1d}")

        val reshaped_tensor = tensor_1d.reshape(LongArrayRef(LongPointer(3L, 4L)))
        println("\n改变形状为3x4:\n ${reshaped_tensor}")

        val view_tensor = tensor_1d.view(LongArrayRef(LongPointer(3L, 4L)))
        println("\n视为3x4:\n ${view_tensor}")

        val permuted_tensor = reshaped_tensor.permute(LongArrayRef(LongPointer(1L, 0L)))
        println("\n置换为4x3:\n ${permuted_tensor}")
        println("原始形状: ${reshaped_tensor.sizes()}")
        println("置换后形状: ${permuted_tensor.sizes()}")

        // 34-37. 张量索引与掩码
        val data2D = LongPointer(1L, 2L, 3L, 4L, 5L, 6L, 7L, 8L, 9L, 10L, 11L, 12L)
        val tensor_2d = tensor(LongArrayRef(data2D, LongPointer(3L, 4L)))
        println("原始张量:\n ${tensor_2d}")

        val index = TensorIndexArrayRef(LongPointer(1L, 2L))
        val element = tensor_2d.index(index)
        println("\n在 [1, 2] 的元素: ${element}")
        println("值: ${element.item().toDouble()}")

        val row_1 = tensor_2d.index(TensorIndexArrayRef(LongPointer(1L)))
        println("\n第二行（索引1）:\n ${row_1}")

        val col_2 = tensor_2d.index(Colon.get(), LongPointer(2L))
        println("\n第三列（索引2）:\n ${col_2}")

        val mask = tensor_2d.gt(Scalar(7L))
        println("\n布尔掩码（张量 > 7）:\n ${mask}")

        val selected_elements = masked_select(tensor_2d, mask)
        println("\n大于7的元素:\n ${selected_elements}")

        // 33-31. 设备管理
        val device5 = Device(if (cuda_is_available()) DeviceType.CUDA else DeviceType.CPU)
        println("正在使用设备: ${device5}")

        val device4 = Device(DeviceType.CPU)
        val cpu_a = torch.randn(LongArrayRef(LongPointer(2L, 2L)))
        val gpu_b = torch.randn(LongArrayRef(LongPointer(2L, 2L))).to(device4, ScalarType.Long)
        try {
            val c = cpu_a.add(gpu_b)
        } catch (e: RuntimeException) {
            println("在不同设备上执行操作时出错：${e.message}")
        }

        // 25-29. 数据类型转换
        val tensorAData2 = LongPointer(0L, 1L, 0L, 1L)
        val tensor_a = tensor(LongArrayRef(tensorAData2, LongPointer(4L)))
        println("Original tensor: ${tensor_a}, dtype: ${tensor_a.dtype()}")

        val tensor_b = tensor_a.to(ScalarType.Float) //.toTensor();
        println(".float(): ${tensor_b}, dtype: ${tensor_b.dtype()}")

        val tensor_c = tensor_b.to(ScalarType.Long) //.toTensor();
        println(".long(): ${tensor_c}, dtype: ${tensor_c.dtype()}")

        val tensor_d = tensor_a.to(ScalarType.Bool) //.toTensor();
        println(".bool(): ${tensor_d}, dtype: ${tensor_d.dtype()}")

        // 18-21. 广播机制
        val matrixData3 = LongPointer(1L, 2L, 3L, 4L, 5L, 6L)
        val a = tensor(LongArrayRef(matrixData3, LongPointer(2L, 3L)))
        val scalarData = LongPointer(10L)
        val b = tensor(scalarData)

        val c = a.add(b)
        println("Shape of a: ${a.sizes()}")
        println("Shape of b: ${b.sizes()}")
        println("Shape of c: ${c.sizes()}")
        println("Result c:\n ${c}")

        // 掩码操作
        val x1x = torch.randn(LongArrayRef(LongPointer(3L, 4L)))
        val mask2 = x1x.ge(Scalar(0.5))
        val yy = masked_select(x1x, mask2)
        println("\n掩码选择结果: ${yy}")

        val aaData = LongPointer(1L, 2L, 3L, 4L)
        val longRef = LongArrayRef(aaData)
        val aa = torch.tensor(longRef)//, new LongPointer(4));
        val maskData = LongPointer(1L, 1L, 0L, 0L)
        val maskFill = torch.tensor(LongArrayRef(maskData)).to(ScalarType.Bool)
        val ab = aa.masked_fill(maskFill, Scalar(-1.0))
        println("\n掩码填充结果: ${ab}")

        // 爱因斯坦求和
        val axData = LongPointer(1L, 2L, 3L)
        val bxData = LongPointer(4L, 5L, 6L)
        val ax = torch.tensor(LongArrayRef(axData, 3))//new LongPointer(3));
        val bx = torch.tensor(LongArrayRef(bxData, 3))//new LongPointer(3));
        val resultx = torch.einsum("i,i->", TensorVector(ax, bx))
        println("\n点积结果: ${resultx}")

        // 矩阵乘法
        val adData = LongPointer(1L, 2L, 3L, 4L)
        val bdData = LongPointer(5L, 6L, 7L, 8L)
        val ad = torch.tensor(LongArrayRef(adData, LongPointer(2L, 2L)))
        val bd = torch.tensor(LongArrayRef(bdData, LongPointer(2L, 2L)))
        val res = torch.einsum("ij,jk->ik", TensorVector(ad, bd))
        println("\n矩阵乘法结果: ${res}")

        // 注意力机制相关
        val queries = torch.randn(LongArrayRef(LongPointer(32L, 1024L, 8L, 64L)))
        val keys = torch.randn(LongArrayRef(LongPointer(32L, 512L, 8L, 64L)))
        val trans = torch.einsum("nqhd,nkhd->nhqk", TensorVector(queries, keys))
        println("\n注意力转置结果形状: ${trans.sizes()}")

        val Q = torch.randn(LongArrayRef(LongPointer(2L, 10L, 64L)))
        val K = torch.randn(LongArrayRef(LongPointer(2L, 10L, 64L)))
        val attention_scores = torch.einsum("bqd,bkd->bqk", TensorVector(Q, K)).div(sqrt(tensor(DoublePointer(64.0))))
        val attention_weights = torch.softmax(attention_scores, -1)
        println("\n注意力权重形状: ${attention_weights.sizes()}")

        // 释放资源
        cpu_tensor_a.close()
        device_tensor.close()
        cpu_tensor_again.close()
        float_tensor_orig.close()
        int_tensor_cast.close()
        int_tensor2.close()
        float_tensor2.close()
        matrix2.close()
        col_vector.close()
        result_col.close()
        row_vector.close()
        result.close()
        tensor_to_split.close()
        for (i in 0 until chunks.size()) {
            chunks[i].close()
        }
        chunks.close()
        tensor_a1.close()
        tensor_b1.close()
        concatenated_rows.close()
        concatenated_cols.close()
        stacked_tensor.close()
        stacked_tensor_dim1.close()
        tensor_1d.close()
        reshaped_tensor.close()
        view_tensor.close()
        permuted_tensor.close()
        tensor_2d.close()
        element.close()
        row_1.close()
        col_2.close()
        mask.close()
        selected_elements.close()
        cpu_a.close()
        gpu_b.close()
        tensor_a.close()
        tensor_b.close()
        tensor_c.close()
        tensor_d.close()
        a.close()
        b.close()
        c.close()
        x1x.close()
        mask2.close()
        yy.close()
        aa.close()
        maskFill.close()
        ab.close()
        ax.close()
        bx.close()
        resultx.close()
        ad.close()
        bd.close()
        res.close()
        queries.close()
        keys.close()
        trans.close()
        Q.close()
        K.close()
        attention_scores.close()
        attention_weights.close()
        catTensors.close()
        floatData1.close()
        intData1.close()
        matrixData2.close()
        colVectorData.close()
        rowVectorData.close()
        tensorAData.close()
        tensorBData.close()
        data2D.close()
        tensorAData2.close()
        maskData.close()
        aaData.close()
        axData.close()
        bxData.close()
        adData.close()
        bdData.close()
        scalarData.close()
    }
}
