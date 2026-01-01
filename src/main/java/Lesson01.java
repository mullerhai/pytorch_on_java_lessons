import org.bytedeco.javacpp.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.List;

import static org.bytedeco.pytorch.global.torch.*;

public class Lesson01 {
    public static void main(String[] args) {
        try {
            /* try to use MKL when available */
            System.setProperty("org.bytedeco.openblas.load", "mkl");

//            System.out.println("PyTorch Version: " + __version__());

            // 检查 CUDA（GPU 支持）是否可用
            boolean cuda_available = cuda_is_available();
            System.out.println("CUDA Available: " + cuda_available);

            if (cuda_available) {
                // 获取可用 GPU 的数量
                System.out.print("Number of GPUs: " + cuda_device_count());
//                System.out.println("Current GPU: " + cuda_current_device());
                // 获取当前 GPU 的名称
                // System.out.print("Current GPU Name: " + cuda_get_device_name(cuda_current_device()));
            } else {
                System.out.println("PyTorch is using CPU.");
            }

            // 创建一个简单的张量
            Tensor x = torch.rand(2, 3);
            System.out.println("成功创建了一个张量:");
            print(x);

            float[][] dataList = {{1, 2}, {3, 4}};

            // 2. 计算数组总长度和形状
            int rows = dataList.length;
            int cols = dataList[0].length;
            int totalElements = rows * cols;

            // 3. 将二维数组展平为一维数组（PyTorch 张量底层是连续内存）
            float[] flatData = new float[totalElements];
            int index = 0;
            for (float[] floats : dataList) {
                for (int j = 0; j < cols; j++) {
                    flatData[index++] = floats[j];
                }
            }

            // 4. 将一维数组转换为 javacpp FloatPointer（PyTorch Java 绑定的核心类型）
            FloatPointer floatPointer = new FloatPointer(flatData);

            // 5. 定义张量形状（rows × cols）
            SizeTPointer shape1 = new SizeTPointer(new long[]{rows, cols});
//            TensorOptions options = new TensorOptions().dtype(kFloat).device(kCPU);
            var tensorOptions = new TensorOptions()
                    .layout(new LayoutOptional(Layout.Strided))
                    .dtype(new ScalarTypeOptional(ScalarType.Float))
                    .device(new DeviceOptional(new Device(DeviceType.CPU)))
                    .memory_format(new MemoryFormatOptional(MemoryFormat.Contiguous));
            // 6. 创建张量（指定数据、形状、数据类型、设备）
            Tensor tensor = torch.tensor(floatPointer, tensorOptions).reshape(new LongArrayRef());
//                    floatPointer,          // 数据指针
//                    shape,                 // 张量形状
//                    torch.float32().tensor(),  // 数据类型（float32）
//                    torch.device("cpu")    // 设备（CPU/GPU，根据环境调整）
//            );

            float[][] data_list = {{1, 2}, {3, 4}};

            // 将二维数组转换为一维数组
            float[] flattened = new float[data_list.length * data_list[0].length];
            int index2 = 0;
            for (int i = 0; i < data_list.length; i++) {
                for (int j = 0; j < data_list[i].length; j++) {
                    flattened[index2++] = data_list[i][j];
                }
            }

            // 创建一维tensor并调整形状
            Tensor tensor_from_list = torch.tensor(flattened).reshape(data_list.length, data_list[0].length);

            
            // 从数组生成的张量
//            float[][] data_list = {{1, 2}, {3, 4}};
//            Tensor tensor_from_list = torch.tensor(data_list);
            System.out.println("从数组生成的张量:");
            print(tensor_from_list);


            // 如果是 long 类型
            long[] flatDataLong = {1, 2, 3, 4};
            LongPointer longPtr = new LongPointer(flatDataLong);
            var tensorOptions2 = new TensorOptions()
                    .layout(new LayoutOptional(Layout.Strided))
                    .dtype(new ScalarTypeOptional(ScalarType.Long))
                    .device(new DeviceOptional(new Device(DeviceType.CPU)))
                    .memory_format(new MemoryFormatOptional(MemoryFormat.Contiguous));
// 注意：Java long 对应 C++ int64 (kLong)
            Tensor longTensor = torch.from_blob(longPtr, new long[]{2, 2}, tensorOptions2).clone();
            System.out.println("从数组生成的 long 类型张量:" + longTensor);
         
            
            // 02 - 从Java数组创建张量
            float[] data_array = {5.0f, 6.0f, 7.0f, 8.0f};
            Tensor data_tensor = torch.tensor(data_array);
            print(data_tensor);

            // 随机张量
            Tensor rand_tensor = torch.rand(4, 3);
            print(rand_tensor);
            
            System.out.println("\n从数组生成的张量:");
            print(rand_tensor);
            System.out.println("数据类型: " + rand_tensor.dtype());
            System.out.println("形状: " + rand_tensor.sizes());

            Tensor tensor_from_array = torch.tensor(data_array);
            System.out.println("\n从数组创建的张量：");
            print(tensor_from_array);
            System.out.println("数据类型: " + tensor_from_array.dtype());
            System.out.println("形状: " + tensor_from_array.sizes());

            // 03
            long[] shape = {2, 3}; // 2 行, 3 列

            // 创建具有特定值的张量
            Tensor zeros_tensor = torch.zeros(shape);
            Tensor ones_tensor = torch.ones(shape);
            Tensor empty_tensor = torch.empty(shape); // 值是任意的

            System.out.println("\n零张量 (形状 " + shape[0] + "x" + shape[1] + "):");
            print(zeros_tensor);
            System.out.println("\n一张量 (形状 " + shape[0] + "x" + shape[1] + "):");
            print(ones_tensor);
            System.out.println("\n空张量 (形状 " + shape[0] + "x" + shape[1] + "):");
            print(empty_tensor);

            // 04
            Tensor ones_int_tensor = torch.ones(shape, tensorOptions);// dtype_int32());
            System.out.println("\n一张量 (dtype=torch.int32):");
            print(ones_int_tensor);

            // 05
            // 创建带随机值的张量
            Tensor rand_tensor2 = torch.rand(shape); // 均匀分布 [0, 1)
            Tensor randn_tensor = torch.randn(shape); // 标准正态分布

            System.out.println("\n随机张量 (均匀分布 [0, 1), 形状 " + shape[0] + "x" + shape[1] + "):");
            print(rand_tensor2);
            System.out.println("\n随机张量 (标准正态分布, 形状 " + shape[0] + "x" + shape[1] + "):");
            print(randn_tensor);

            // 06
            // 使用现有张量作为模板
            Tensor base_tensor = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{1, 2}, {3, 4}}))).to(ScalarType.Float);
            System.out.println("\n基础张量 (形状 " + base_tensor.sizes() + ", dtype " + base_tensor.dtype() + "):");
            print(base_tensor);

            // 创建与基础张量属性匹配的张量
            Tensor zeros_like_base = torch.zeros_like(base_tensor);
            Tensor rand_like_base = torch.rand_like(base_tensor);

            System.out.println("\n类似基础张量的零张量:");
            print(zeros_like_base);
            System.out.println("形状: " + zeros_like_base.sizes() + ", dtype: " + zeros_like_base.dtype());

            System.out.println("\n类似基础张量的随机张量:");
            print(rand_like_base);
            System.out.println("形状: " + rand_like_base.sizes() + ", dtype: " + rand_like_base.dtype());

            // 07
            // 创建两个张量
            var floats = new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}};
            var floatPointers = new FloatPointer(convertAnyDimFloatArrayToBuffer(floats));
            Tensor a = torch.tensor(floatPointers);
            Tensor b = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}})));

            // 加法
            Tensor sum_tensor = torch.add(a, b);
            System.out.println("加法 (a + b):");
            print(sum_tensor);
            System.out.println("加法 (torch.add(a, b)):");
            print(add(a, b));

            // 减法
            Tensor diff_tensor = torch.sub(a, b);
            System.out.println("\n减法 (a - b):");
            print(diff_tensor);

            // 按元素乘法
            Tensor mul_tensor = torch.mul(a, b);
            System.out.println("\n按元素乘法 (a * b):");
            print(mul_tensor);
            System.out.println("按元素乘法 (torch.mul(a, b)):");
            print(mul(a, b));

            // 除法
            Tensor div_tensor = torch.div(a, b);
            System.out.println("\n除法 (a / b):");
            print(div_tensor);

            // 幂运算
            Tensor pow_tensor = torch.pow(a,new Scalar(2));
            System.out.println("\n幂运算 (a ** 2):");
            print(pow_tensor);
            System.out.println("幂运算 (torch.pow(a, 2)):");
            print(pow(a, new Scalar(2)));

            // 08
            var fl = new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}};
            
//            var floatPointers2 = new FloatPointer(fl);
            Tensor a2 = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(fl)));
            Tensor b2 = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{5.0f, 6.0f}, {7.0f, 8.0f}})));

            System.out.println("原始张量 'a2':");
            print(a2);

            // 执行就地加法
            a2.add_(b2); // a 被直接修改
            System.out.println("\na2.add_(b2) 后张量 'a2':");
            print(a2);

            // 另一个就地操作
            a2.mul_(2); // 将 'a2' 就地乘以 2
            System.out.println("\na2.mul_(2) 后张量 'a2':");
            print(a2);

            // 09
            Tensor t = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}})));
            float scalar = 10.0f;

            // 加标量
            System.out.println("t + 标量:");
            print(add(t, new Scalar(scalar)));

            // 乘以标量
            System.out.println("\nt * 标量:");
            print(mul(t, new Scalar(scalar)));

            // 减去标量
            System.out.println("\nt - 标量:");
            print(sub(t, new Scalar(scalar)));

            // 10
            Tensor t2 = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{1.0f, 4.0f}, {9.0f, 16.0f}})));

            // 平方根
            System.out.println("平方根 (torch.sqrt(t2)):");
            print(sqrt(t2));

            // 指数
            System.out.println("\n指数 (torch.exp(t2)):");
            print(exp(t2)); // e^x

            // 自然对数
            // 注意：确保对数的值为正
            Tensor t_pos = torch.add(abs(t), new Scalar(1e-6f)); // 添加小的 epsilon 以提高稳定性（如果存在零）
            System.out.println("\n自然对数 (torch.log(t_pos)):");
            print(log(t_pos));

            // 绝对值
            Tensor t_neg = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{-1.0f, 2.0f}, {-3.0f, 4.0f}})));
            System.out.println("\n绝对值 (torch.abs(t_neg)):");
            print(abs(t_neg));

            // 11
            Tensor t3 = torch.tensor(new FloatPointer(convertAnyDimFloatArrayToBuffer(new float[][]{{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}})));
            System.out.println("原始张量:");
            print(t3);

            // 所有元素的和
            Tensor total_sum = torch.sum(t3);
            System.out.println("\n所有元素的和 (torch.sum(t3)):");
            print(total_sum);

            // 所有元素的平均值
            // 注意：平均值计算需要浮点张量
            Tensor mean_val = torch.mean(t3.to(ScalarType.Float));
            System.out.println("所有元素的平均值 (torch.mean(t3.float())):");
            print(mean_val);

            // 最大值
            Tensor max_val = torch.max(t3);
            System.out.println("张量中的最大值 (torch.max(t3)):");
            print(max_val);

            // 最小值
            Tensor min_val = torch.min(t3);
            System.out.println("张量中的最小值 (torch.min(t3)):");
            print(min_val);

            // 12
            // 创建张量
            Tensor a3 = torch.tensor(new int[][]{{1, 2}, {3, 4}});
            Tensor b3 = torch.tensor(new int[][]{{1, 5}, {0, 4}});
            System.out.println("张量 'a':");
            print(a3);
            System.out.println("张量 'b':");
            print(b3);

            // 相等检查
            System.out.println("\na3 == b3:");
            print(equal(a3, b3));

            // 大于检查
            System.out.println("\na3 > b3:");
            print(gt(a3, b3));

            // 小于或等于检查
            System.out.println("\na3 <= b3:");
            print(le(a3, b3));

            // 13
            // 创建布尔张量
            var bool1 = new Boolean[][]{{true, false}, {true, true}};
            var bool2 = new Boolean[][]{{false, true}, {true, false}};
            var bbuf = convertAnyDimBoolArrayToBuffer(bool1);
            Tensor bool_a = torch.tensor(new BoolArrayRef(bbuf));
            Tensor bool_b = torch.tensor(new BoolPointer(convertAnyDimBoolArrayToBuffer(bool2)));

            System.out.println("布尔张量 'bool_a':");
            print(bool_a);
            System.out.println("布尔张量 'bool_b':");
            print(bool_b);

            // 逻辑与
            System.out.println("\ntorch.logical_and(bool_a, bool_b):");
            print(logical_and(bool_a, bool_b));

            // 逻辑或
            System.out.println("\ntorch.logical_or(bool_a, bool_b):");
            print(logical_or(bool_a, bool_b));

            // 逻辑非
            System.out.println("\ntorch.logical_not(bool_a):");
            print(logical_not(bool_a));

            // 19
            // 打印PyTorch版本
//            System.out.println("PyTorch Version: " + __version__());

            // 检查CUDA（GPU支持）是否可用
            if (cuda_is_available()) {
//                System.out.println("CUDA is available. Device: " + cuda_get_device_name(0));
                // 获取PyTorch将使用的默认设备
                Device device =new Device(DeviceType.CPU);
                System.out.println("Default device: " + device);
            } else {
                System.out.println("CUDA not available. Using CPU.");
                Device device =new Device(DeviceType.CPU);
                System.out.println("Default device: " + device);
            }

//            FloatComplexArrayRef
//            DoubleComplexArrayRef
//            ShortArrayRef
//            ByteArrayRef
//            BFloat16ArrayRef
//            StringArrayRef
//            HalfArrayRef()
            // 20
            // 从Java数组创建张量
            int[][] data = {{1, 2, 3}, {4, 5, 6}};
            Tensor tensor_from_list2 = torch.tensor(new IntPointer(convertAnyDimIntArrayToBuffer(data))).view(new LongArrayRef());

            System.out.println("从数组创建的张量：");
            print(tensor_from_list2);
            System.out.println("形状: " + tensor_from_list2.sizes());
            System.out.println("数据类型: " + tensor_from_list2.dtype()); // 通常默认为int64

            // 21
            Tensor tensor_float32 = torch.tensor(new IntPointer(convertAnyDimIntArrayToBuffer(data))).to(ScalarType.Float);

            System.out.println("\nfloat32数据类型的张量：");
            print(tensor_float32);
            System.out.println("形状: " + tensor_float32.sizes());
            System.out.println("数据类型: " + tensor_float32.dtype()); // 现在是float32

            // 22
            Tensor zeros_tensor2 = torch.zeros(3, 4);
            System.out.println("\n全零张量 (3x4)：");
            print(zeros_tensor2);

            // 创建一个2x2的全一张量，类型为整数
            Tensor ones_tensor_int2 = torch.ones(2, 2).to(ScalarType.Int);
            System.out.println("\n全一张量 (2x2, int32)：");
            print(ones_tensor_int2);

            // 创建一个表示数字范围的一维张量
            Tensor range_tensor = torch.arange(new Scalar(0),new Scalar(5), new Scalar(1)); // 类似于Python的range函数
            System.out.println("\n范围张量 (0到4)：");
            print(range_tensor);

            // 创建一个包含随机值（0到1均匀分布）的2x3张量
            Tensor rand_tensor21 = torch.rand(2, 3);
            System.out.println("\n随机张量 (2x3)：");
            print(rand_tensor21);

            // 23
            Tensor a4 = torch.tensor(new int[][]{{1, 2}, {3, 4}}).to(ScalarType.Float);
            Tensor b4 = torch.ones(2, 2); // 默认为float32

            System.out.println("张量 'a4'：");
            print(a4);
            System.out.println("张量 'b4'：");
            print(b4);

            // 元素级加法
            Tensor sum_tensor2 = torch.add(a4, b4);
            System.out.println("\n元素级和 (a4 + b4)：");
            print(sum_tensor2);

            // 元素级乘法
            Tensor prod_tensor = torch.mul(a4, b4);
            System.out.println("\n元素级积 (a4 * b4)：");
            print(prod_tensor);

            // 标量乘法
            Tensor scalar_mult = torch.mul(a4, new Scalar(3));
            System.out.println("\n标量乘法 (a4 * 3)：");
            print(scalar_mult);

            // 就地加法（修改张量'a'）
            System.out.println("\n就地加法前 'a4'：");
            print(a4);
            a4.add_(b4); // 注意就地操作的下划线后缀
            System.out.println("就地加法后 'a4' (a4.add_(b4))：");
            print(a4);

            // 矩阵乘法
            // 确保维度兼容矩阵乘法
            // 让我们创建兼容的张量：x (2x3), y (3x2)
            Tensor x2 = torch.rand(2, 3);
            Tensor y = torch.rand(3, 2);
            Tensor matmul_result = torch.matmul(x2, y);
            System.out.println("\n矩阵乘法 (x @ y)：");
            System.out.println("张量 x2 的形状: " + x2.sizes() + ", 张量 y 的形状: " + y.sizes());
            System.out.println("结果形状: " + matmul_result.sizes());
            print(matmul_result);

        } catch (Exception e) {
            e.printStackTrace();
        }
    }


    public static FloatBuffer convertAnyDimFloatArrayToBuffer(Object multiDimArray) {
        // 1. 递归展平任意维度数组
        List<Float> flatList = new ArrayList<>();
        flattenFloatArray(multiDimArray, flatList);

        // 2. 转换为一维 float 数组
        float[] flatArray = new float[flatList.size()];
        for (int i = 0; i < flatList.size(); i++) {
            flatArray[i] = flatList.get(i);
        }

        // 3. 创建直接内存 FloatBuffer
        return ByteBuffer
                .allocateDirect(flatArray.length * Float.BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .put(flatArray);
    }

    /**
     * 递归展平任意维度的 float 数组
     * @param array 任意维度的数组（Object 类型接收）
     * @param flatList 存储展平后元素的列表
     */
    private static void flattenFloatArray(Object array, List<Float> flatList) {
        if (array instanceof float[]) {
            // 基础情况：一维数组，直接添加元素
            float[] arr = (float[]) array;
            for (float num : arr) {
                flatList.add(num);
            }
        } else if (array instanceof Object[]) {
            // 递归情况：多维数组（拆分为 Object[] 遍历）
            Object[] arr = (Object[]) array;
            for (Object element : arr) {
                flattenFloatArray(element, flatList);
            }
        } else {
            throw new IllegalArgumentException("输入不是有效的 float 多维数组");
        }
    }


    public static IntBuffer convertAnyDimIntArrayToBuffer(Object multiDimArray) {
        // 1. 递归展平任意维度数组
        List<Integer> flatList = new ArrayList<>();
        flattenIntArray(multiDimArray, flatList);

        // 2. 转换为一维 int 数组
        int[] flatArray = new int[flatList.size()];
        for (int i = 0; i < flatList.size(); i++) {
            flatArray[i] = flatList.get(i);
        }

        // 3. 创建直接内存 IntBuffer
        return ByteBuffer
                .allocateDirect(flatArray.length * Integer.BYTES)
                .order(ByteOrder.nativeOrder())
                .asIntBuffer()
                .put(flatArray);
    }

    /**
     * 递归展平任意维度的 int 数组
     * @param array 任意维度的数组（Object 类型接收）
     * @param flatList 存储展平后元素的列表
     */
    private static void flattenIntArray(Object array, List<Integer> flatList) {
        if (array instanceof int[]) {
            // 基础情况：一维数组，直接添加元素
            int[] arr = (int[]) array;
            for (int num : arr) {
                flatList.add(num);
            }
        } else if (array instanceof Object[]) {
            // 递归情况：多维数组（拆分为 Object[] 遍历）
            Object[] arr = (Object[]) array;
            for (Object element : arr) {
                flattenIntArray(element, flatList);
            }
        } else {
            throw new IllegalArgumentException("输入不是有效的 int 多维数组");
        }
    }


    /**
     * 任意维度 boolean 数组转 ByteBuffer（等效 BoolBuffer）
     * @param multiDimArray 任意维度的 boolean 数组（如 boolean[][], boolean[][][]）
     * @return 展平后的 ByteBuffer
     */
    public static ByteBuffer convertAnyDimBoolArrayToBuffer(Object multiDimArray) {
        // 1. 递归展平任意维度布尔数组
        List<Boolean> flatList = new ArrayList<>();
        flattenBoolArray(multiDimArray, flatList);

        // 2. 转换为 byte 数组
        byte[] byteArray = new byte[flatList.size()];
        for (int i = 0; i < flatList.size(); i++) {
            byteArray[i] = flatList.get(i) ? (byte) 1 : (byte) 0;
        }

        // 3. 创建直接内存 ByteBuffer
        return ByteBuffer
                .allocateDirect(byteArray.length)
                .order(ByteOrder.nativeOrder())
                .put(byteArray);
    }

    /**
     * 递归展平任意维度的 boolean 数组
     * @param array 任意维度的布尔数组（Object 接收）
     * @param flatList 存储展平后元素的列表
     */
    private static void flattenBoolArray(Object array, List<Boolean> flatList) {
        if (array instanceof boolean[]) {
            // 基础情况：一维布尔数组
            boolean[] arr = (boolean[]) array;
            for (boolean b : arr) {
                flatList.add(b);
            }
        } else if (array instanceof Object[]) {
            // 递归情况：多维数组（拆分为 Object[] 遍历）
            Object[] arr = (Object[]) array;
            for (Object element : arr) {
                flattenBoolArray(element, flatList);
            }
        } else {
            throw new IllegalArgumentException("输入不是有效的 boolean 多维数组");
        }
    }
}
