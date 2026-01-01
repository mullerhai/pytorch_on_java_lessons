import org.bytedeco.javacpp.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.*;
public class Lesson02_2 {
    public static void main(String[] args) {
        // 48. 设备管理与张量移动
        Device device6 = new Device(cuda_is_available() ? DeviceType.CUDA : DeviceType.CPU);
        Tensor cpu_tensor_a = torch.randn(new LongArrayRef(new LongPointer(2, 2)));
        System.out.printf("\n张量在CPU上: %s\n %s%n", cpu_tensor_a.device(), cpu_tensor_a);

        Tensor device_tensor = cpu_tensor_a.to(device6, ScalarType.Float);
        System.out.printf("\n张量已移动到 %s:\n %s%n", device_tensor.device(), device_tensor);

        Tensor cpu_tensor_again = device_tensor.to(new Device(DeviceType.CPU), ScalarType.Float);
        System.out.printf("\n张量已移回CPU: %s\n %s%n", cpu_tensor_again.device(), cpu_tensor_again);

        if (!device_tensor.device().equals(cpu_tensor_a.device())) {
            System.out.println("\n在不同设备上的张量相加会导致错误。");
            Tensor result_on_device = device_tensor.add(device_tensor);
            System.out.printf("在 %s 上的操作结果:\n %s%n", result_on_device.device(), result_on_device);
        } else {
            System.out.println("\n两个张量都在CPU上，相加没问题。");
            Tensor result_on_cpu = cpu_tensor_a.add(cpu_tensor_again);
            System.out.printf("在 %s 上的操作结果:\n %s%n", result_on_cpu.device(), result_on_cpu);
        }

        // 47. 浮点张量转换为int32
        FloatPointer floatData1 = new FloatPointer(1.1f, 2.7f, 3.5f, 4.9f);
        Tensor float_tensor_orig = torch.tensor(new FloatArrayRef(floatData1, new FloatPointer(4)));
        System.out.printf("\n原始浮点张量: %s%n", float_tensor_orig);
        System.out.printf("数据类型: %s%n", float_tensor_orig.dtype());

        Tensor int_tensor_cast = float_tensor_orig.to(ScalarType.Int));
        System.out.printf("\n转换为整数张量: %s%n", int_tensor_cast);
        System.out.printf("数据类型: %s%n", int_tensor_cast.dtype());

        // 46. 整数张量转换为float32
        LongPointer intData1 = new LongPointer(1, 2, 3, 4);
        Tensor int_tensor2 = torch.tensor(new LongArrayRef(intData1, new LongPointer(4)));
        System.out.printf("\n整数张量:%s%n", int_tensor2);
        System.out.printf("数据类型:%s%n", int_tensor2.dtype());

        Tensor float_tensor2 = int_tensor2.to(ScalarType.Float);
        System.out.printf("\n转换为浮点张量: %s%n", float_tensor2);
        System.out.printf("数据类型:%s%n", float_tensor2.dtype());

        // 45. 广播加法 - 矩阵+列向量
        LongPointer matrixData2 = new LongPointer(1, 2, 3, 4, 5, 6, 7, 8, 9);
        Tensor matrix2 = torch.tensor(new LongArrayRef(matrixData2, new LongPointer(3, 3)));
        LongPointer colVectorData = new LongPointer(100, 200, 300);
        Tensor col_vector = torch.tensor(new LongArrayRef(colVectorData, new LongPointer(3, 1)));
        System.out.printf("\n矩阵（3x3）:\n %s%n", matrix2);
        System.out.printf("列向量（3x1）:\n %s%n", col_vector);

        Tensor result_col = matrix2.add(col_vector);
        System.out.printf("\n矩阵 + 列向量（广播）:\n %s%n", result_col);

        // 44. 广播加法 - 矩阵+行向量
        LongPointer rowVectorData = new LongPointer(10, 20, 30);
        Tensor row_vector = torch.tensor(new LongArrayRef(rowVectorData, new LongPointer(1, 3)));
        System.out.printf("\n矩阵（3x3）:\n %s%n", matrix2);
        System.out.printf("行向量（1x3）:\n %s%n", row_vector);

        Tensor result = matrix2.add(row_vector);
        System.out.printf("\n矩阵 + 行向量（广播）:\n %s%n", result);

        // 43. 张量拆分
        Tensor tensor_to_split = torch.arange(new Scalar(24)).reshape(new LongArrayRef(new LongPointer(6, 4)));
        System.out.printf("\n待拆分张量（6x4）:\n %s%n", tensor_to_split);

        TensorVector chunks = chunk(tensor_to_split, 3, 0);
        System.out.println("\n拆分为3个部分:");
        for (int i = 0; i < chunks.size(); i++) {
            System.out.printf("部分 %d（形状 %s）:\n %s%n", i, chunks.get(i).sizes(), chunks.get(i));
        }

        // 40-42. 张量连接与堆叠
        LongPointer tensorAData = new LongPointer(1, 2, 3, 4, 5, 6);
        LongPointer tensorBData = new LongPointer(7, 8, 9, 10, 11, 12);
        Tensor tensor_a1 = torch.tensor(new LongArrayRef(tensorAData, new LongPointer(2, 3)));
        Tensor tensor_b1 = torch.tensor(new LongArrayRef(tensorBData, new LongPointer(2, 3)));
        System.out.printf("\n张量A:\n %s%n", tensor_a1);
        System.out.printf("张量B:\n %s%n", tensor_b1);

        TensorVector catTensors = new TensorVector(tensor_a1, tensor_b1);
        Tensor concatenated_rows = cat(catTensors, 0);
        System.out.printf("\n沿行连接（dim=0）:\n %s%n", concatenated_rows);
        System.out.printf("形状: %s%n", concatenated_rows.sizes());

        Tensor concatenated_cols = cat(catTensors, 1);
        System.out.printf("\n沿列连接（dim=1）:\n %s%n", concatenated_cols);
        System.out.printf("形状: %s%n", concatenated_cols.sizes());

        Tensor stacked_tensor = stack(catTensors, 0);
        System.out.printf("\n堆叠的张量（dim=0）:\n %s%n", stacked_tensor);
        System.out.printf("形状: %s%n", stacked_tensor.sizes());

        Tensor stacked_tensor_dim1 = stack(catTensors, 1);
        System.out.printf("\n堆叠的张量（dim=1）:\n %s%n", stacked_tensor_dim1);
        System.out.printf("形状: %s%n", stacked_tensor_dim1.sizes());

        // 38-39. 张量变形与维度置换
        Tensor tensor_1d = torch.arange(new Scalar(12));
        System.out.printf("\n原始一维张量:\n %s%n", tensor_1d);

        Tensor reshaped_tensor = tensor_1d.reshape(new LongArrayRef(new LongPointer(3, 4)));
        System.out.printf("\n改变形状为3x4:\n %s%n", reshaped_tensor);

        Tensor view_tensor = tensor_1d.view(new LongArrayRef(new LongPointer(3, 4)));
        System.out.printf("\n视为3x4:\n %s%n", view_tensor);

        Tensor permuted_tensor = reshaped_tensor.permute(new LongArrayRef(new LongPointer(1, 0)));
        System.out.printf("\n置换为4x3:\n %s%n", permuted_tensor);
        System.out.printf("原始形状: %s%n", reshaped_tensor.sizes());
        System.out.printf("置换后形状: %s%n", permuted_tensor.sizes());

        // 34-37. 张量索引与掩码
        LongPointer data2D = new LongPointer(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        Tensor tensor_2d = tensor(new LongArrayRef(data2D, new LongPointer(3, 4)));
        System.out.printf("原始张量:\n %s%n", tensor_2d);

        var index = new TensorIndexArrayRef(new LongPointer(1, 2));
        Tensor element = tensor_2d.index(index);
        System.out.printf("\n在 [1, 2] 的元素: %s%n", element);
        System.out.printf("值: %f%n", element.item().toDouble());

        Tensor row_1 = tensor_2d.index(new TensorIndexArrayRef(new LongPointer(1)));
        System.out.printf("\n第二行（索引1）:\n %s%n", row_1);

        Tensor col_2 = tensor_2d.index(Colon.get(), new LongPointer(2));
        System.out.printf("\n第三列（索引2）:\n %s%n", col_2);

        Tensor mask = tensor_2d.gt(new Scalar(7));
        System.out.printf("\n布尔掩码（张量 > 7）:\n %s%n", mask);

        Tensor selected_elements = masked_select(tensor_2d, mask);
        System.out.printf("\n大于7的元素:\n %s%n", selected_elements);

        // 33-31. 设备管理
        Device device5 = new Device(cuda_is_available() ? DeviceType.CUDA : DeviceType.CPU);
        System.out.printf("正在使用设备: %s%n", device5);

        Device device4 = new Device(DeviceType.CPU);
        Tensor cpu_a = torch.randn(new LongArrayRef(new LongPointer(2, 2)));
        Tensor gpu_b = torch.randn(new LongArrayRef(new LongPointer(2, 2))).to(device4, ScalarType.Long);
        try {
            Tensor c = cpu_a.add(gpu_b);
        } catch (RuntimeException e) {
            System.out.printf("在不同设备上执行操作时出错：%s%n", e.getMessage());
        }

        // 25-29. 数据类型转换
        LongPointer tensorAData2 = new LongPointer(0, 1, 0, 1);
        Tensor tensor_a = tensor(new LongArrayRef(tensorAData2, new LongPointer(4)));
        System.out.printf("Original tensor: %s, dtype: %s%n", tensor_a, tensor_a.dtype());

        Tensor tensor_b = tensor_a.to(ScalarType.Float); //.toTensor();
        System.out.printf(".float(): %s, dtype: %s%n", tensor_b, tensor_b.dtype());

        Tensor tensor_c = tensor_b.to(ScalarType.Long); //.toTensor();
        System.out.printf(".long(): %s, dtype: %s%n", tensor_c, tensor_c.dtype());

        Tensor tensor_d = tensor_a.to(ScalarType.Bool); //.toTensor();
        System.out.printf(".bool(): %s, dtype: %s%n", tensor_d, tensor_d.dtype());

        // 18-21. 广播机制
        LongPointer matrixData3 = new LongPointer(1, 2, 3, 4, 5, 6);
        Tensor a = tensor(new LongArrayRef(matrixData3, new LongPointer(2, 3)));
        LongPointer scalarData = new LongPointer(10);
        Tensor b = tensor(scalarData);

        Tensor c = a.add(b);
        System.out.printf("Shape of a: %s%n", a.sizes());
        System.out.printf("Shape of b: %s%n", b.sizes());
        System.out.printf("Shape of c: %s%n", c.sizes());
        System.out.printf("Result c:\n %s%n", c);

        // 掩码操作
        Tensor x1x = torch.randn(new LongArrayRef(new LongPointer(3, 4)));
        Tensor mask2 = x1x.ge(new Scalar(0.5));
        Tensor yy = masked_select(x1x, mask2);
        System.out.printf("\n掩码选择结果: %s%n", yy);

        LongPointer aaData = new LongPointer(1, 2, 3, 4);
        var longRef = new LongArrayRef(aaData);
        Tensor aa = torch.tensor(longRef);//, new LongPointer(4));
        LongPointer maskData = new LongPointer(1, 1, 0, 0);
        Tensor maskFill = torch.tensor(new LongArrayRef(maskData)).to(ScalarType.Bool));
        Tensor ab = aa.masked_fill(maskFill, new Scalar(-1.0));
        System.out.printf("\n掩码填充结果: %s%n", ab);

        // 爱因斯坦求和
        LongPointer axData = new LongPointer(1, 2, 3);
        LongPointer bxData = new LongPointer(4, 5, 6);
        Tensor ax = torch.tensor(new LongArrayRef(axData, 3));//new LongPointer(3));
        Tensor bx = torch.tensor(new LongArrayRef(bxData, 3));//new LongPointer(3));
        Tensor resultx = torch.einsum("i,i->", new TensorVector(ax, bx));
        System.out.printf("\n点积结果: %s%n", resultx);

        // 矩阵乘法
        LongPointer adData = new LongPointer(1, 2, 3, 4);
        LongPointer bdData = new LongPointer(5, 6, 7, 8);
        Tensor ad = torch.tensor(new LongArrayRef(adData, new LongPointer(2, 2));
        Tensor bd = torch.tensor(new LongArrayRef(bdData, new LongPointer(2, 2));
        Tensor res = torch.einsum("ij,jk->ik", new TensorVector(ad, bd));
        System.out.printf("\n矩阵乘法结果: %s%n", res);

        // 注意力机制相关
        Tensor queries = torch.randn(new LongArrayRef(new LongPointer(32, 1024, 8, 64)));
        Tensor keys = torch.randn(new LongArrayRef(new LongPointer(32, 512, 8, 64)));
        Tensor trans = torch.einsum("nqhd,nkhd->nhqk", new TensorVector(queries, keys));
        System.out.printf("\n注意力转置结果形状: %s%n", trans.sizes());

        Tensor Q = torch.randn(new LongArrayRef(new LongPointer(2, 10, 64)));
        Tensor K = torch.randn(new LongArrayRef(new LongPointer(2, 10, 64)));
        Tensor attention_scores = torch.einsum("bqd,bkd->bqk", new TensorVector(Q, K)).div(sqrt(tensor(new DoublePointer(64.0))));
        Tensor attention_weights = torch.softmax(attention_scores, -1);
        System.out.printf("\n注意力权重形状: %s%n", attention_weights.sizes());

        // 释放资源
        cpu_tensor_a.close();
        device_tensor.close();
        cpu_tensor_again.close();
        float_tensor_orig.close();
        int_tensor_cast.close();
        int_tensor2.close();
        float_tensor2.close();
        matrix2.close();
        col_vector.close();
        result_col.close();
        row_vector.close();
        result.close();
        tensor_to_split.close();
        for (int i = 0; i < chunks.size(); i++) {
            chunks.get(i).close();
        }
        chunks.close();
        tensor_a1.close();
        tensor_b1.close();
        concatenated_rows.close();
        concatenated_cols.close();
        stacked_tensor.close();
        stacked_tensor_dim1.close();
        tensor_1d.close();
        reshaped_tensor.close();
        view_tensor.close();
        permuted_tensor.close();
        tensor_2d.close();
        element.close();
        row_1.close();
        col_2.close();
        mask.close();
        selected_elements.close();
        cpu_a.close();
        gpu_b.close();
        tensor_a.close();
        tensor_b.close();
        tensor_c.close();
        tensor_d.close();
        a.close();
        b.close();
        c.close();
        x1x.close();
        mask2.close();
        yy.close();
        aa.close();
        maskFill.close();
        ab.close();
        ax.close();
        bx.close();
        resultx.close();
        ad.close();
        bd.close();
        res.close();
        queries.close();
        keys.close();
        trans.close();
        Q.close();
        K.close();
        attention_scores.close();
        attention_weights.close();
        catTensors.close();
        floatData1.close();
        intData1.close();
        matrixData2.close();
        colVectorData.close();
        rowVectorData.close();
        tensorAData.close();
        tensorBData.close();
        data2D.close();
        tensorAData2.close();
        maskData.close();
        aaData.close();
        axData.close();
        bxData.close();
        adData.close();
        bdData.close();
        scalarData.close();
    }
}
