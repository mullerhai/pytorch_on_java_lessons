import org.bytedeco.javacpp.*
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch

import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.util.*

org.bytedeco.pytorch.global.torch.*

class Lesson01 {
    companion object {
        @JvmStatic
        fun main(args: Array<String>) {
            try {
                /* try to use MKL when available */
                System.setProperty("org.bytedeco.openblas.load", "mkl")

                // 检查 CUDA（GPU 支持）是否可用
                val cuda_available = cuda_is_available()
                println("CUDA Available: $cuda_available")

                if (cuda_available) {
                    // 获取可用 GPU 的数量
                    print("Number of GPUs: ${cuda_device_count()}")
                } else {
                    println("PyTorch is using CPU.")
                }

                // 创建一个简单的张量
                val x = torch.rand(2, 3)
                println("成功创建了一个张量:")
                print(x)

                val dataList = arrayOf(floatArrayOf(1f, 2f), floatArrayOf(3f, 4f))

                // 2. 计算数组总长度和形状
                val rows = dataList.size
                val cols = dataList[0].size
                val totalElements = rows * cols

                // 3. 将二维数组展平为一维数组（PyTorch 张量底层是连续内存）
                val flatData = FloatArray(totalElements)
                var index = 0
                for (floats in dataList) {
                    for (j in 0 until cols) {
                        flatData[index++] = floats[j]
                    }
                }

                // 4. 将一维数组转换为 javacpp FloatPointer（PyTorch Java 绑定的核心类型）
                val floatPointer = FloatPointer(*flatData)

                // 5. 定义张量形状（rows × cols）
                val shape1 = SizeTPointer(*longArrayOf(rows.toLong(), cols.toLong()))
                val tensorOptions = TensorOptions()
                    .layout(LayoutOptional(Layout.Strided))
                    .dtype(ScalarTypeOptional(ScalarType.Float))
                    .device(DeviceOptional(Device(DeviceType.CPU)))
                    .memory_format(MemoryFormatOptional(MemoryFormat.Contiguous))
                // 6. 创建张量（指定数据、形状、数据类型、设备）
                val tensor = torch.tensor(floatPointer, tensorOptions).reshape(LongArrayRef())

                val data_list = arrayOf(floatArrayOf(1f, 2f), floatArrayOf(3f, 4f))

                // 将二维数组转换为一维数组
                val flattened = FloatArray(data_list.size * data_list[0].size)
                var index2 = 0
                for (i in data_list.indices) {
                    for (j in data_list[i].indices) {
                        flattened[index2++] = data_list[i][j]
                    }
                }

                // 创建一维tensor并调整形状
                val tensor_from_list = torch.tensor(*flattened).reshape(data_list.size, data_list[0].size)

                // 从数组生成的张量
                println("从数组生成的张量:")
                print(tensor_from_list)

                // 如果是 long 类型
                val flatDataLong = longArrayOf(1L, 2L, 3L, 4L)
                val longPtr = LongPointer(*flatDataLong)
                val tensorOptions2 = TensorOptions()
                    .layout(LayoutOptional(Layout.Strided))
                    .dtype(ScalarTypeOptional(ScalarType.Long))
                    .device(DeviceOptional(Device(DeviceType.CPU)))
                    .memory_format(MemoryFormatOptional(MemoryFormat.Contiguous))
                // 注意：Java long 对应 C++ int64 (kLong)
                val longTensor = torch.from_blob(longPtr, longArrayOf(2L, 2L), tensorOptions2).clone()
                println("从数组生成的 long 类型张量:$longTensor")

                // 02 - 从Java数组创建张量
                val data_array = floatArrayOf(5.0f, 6.0f, 7.0f, 8.0f)
                val data_tensor = torch.tensor(data_array)
                print(data_tensor)

                // 随机张量
                val rand_tensor = torch.rand(4, 3)
                print(rand_tensor)

                println("\n从数组生成的张量:")
                print(rand_tensor)
                println("数据类型: ${rand_tensor.dtype()}")
                println("形状: ${rand_tensor.sizes()}")

                val tensor_from_array = torch.tensor(data_array)
                println("\n从数组创建的张量：")
                print(tensor_from_array)
                println("数据类型: ${tensor_from_array.dtype()}")
                println("形状: ${tensor_from_array.sizes()}")

                // 03
                val shape = longArrayOf(2L, 3L) // 2 行, 3 列

                // 创建具有特定值的张量
                val zeros_tensor = torch.zeros(shape)
                val ones_tensor = torch.ones(shape)
                val empty_tensor = torch.empty(shape) // 值是任意的

                println("\n零张量 (形状 ${shape[0]}x${shape[1]}):")
                print(zeros_tensor)
                println("\n一张量 (形状 ${shape[0]}x${shape[1]}):")
                print(ones_tensor)
                println("\n空张量 (形状 ${shape[0]}x${shape[1]}):")
                print(empty_tensor)

                // 04
                val ones_int_tensor = torch.ones(shape, tensorOptions)
                println("\n一张量 (dtype=torch.int32):")
                print(ones_int_tensor)

                // 05
                // 创建带随机值的张量
                val rand_tensor2 = torch.rand(shape) // 均匀分布 [0, 1)
                val randn_tensor = torch.randn(shape) // 标准正态分布

                println("\n随机张量 (均匀分布 [0, 1), 形状 ${shape[0]}x${shape[1]}):")
                print(rand_tensor2)
                println("\n随机张量 (标准正态分布, 形状 ${shape[0]}x${shape[1]}):")
                print(randn_tensor)

                // 06
                // 使用现有张量作为模板
                val base_tensor = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(1f, 2f), floatArrayOf(3f, 4f))))).to(ScalarType.Float)
                println("\n基础张量 (形状 ${base_tensor.sizes()}, dtype ${base_tensor.dtype()}):")
                print(base_tensor)

                // 创建与基础张量属性匹配的张量
                val zeros_like_base = torch.zeros_like(base_tensor)
                val rand_like_base = torch.rand_like(base_tensor)

                println("\n类似基础张量的零张量:")
                print(zeros_like_base)
                println("形状: ${zeros_like_base.sizes()}, dtype: ${zeros_like_base.dtype()}")

                println("\n类似基础张量的随机张量:")
                print(rand_like_base)
                println("形状: ${rand_like_base.sizes()}, dtype: ${rand_like_base.dtype()}")

                // 07
                // 创建两个张量
                val floats = arrayOf(floatArrayOf(1.0f, 2.0f), floatArrayOf(3.0f, 4.0f))
                val floatPointers = FloatPointer(convertAnyDimFloatArrayToBuffer(floats))
                val a = torch.tensor(floatPointers)
                val b = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(5.0f, 6.0f), floatArrayOf(7.0f, 8.0f))))) 

                // 加法
                val sum_tensor = torch.add(a, b)
                println("加法 (a + b):")
                print(sum_tensor)
                println("加法 (torch.add(a, b)):")
                print(add(a, b))

                // 减法
                val diff_tensor = torch.sub(a, b)
                println("\n减法 (a - b):")
                print(diff_tensor)

                // 按元素乘法
                val mul_tensor = torch.mul(a, b)
                println("\n按元素乘法 (a * b):")
                print(mul_tensor)
                println("按元素乘法 (torch.mul(a, b)):")
                print(mul(a, b))

                // 除法
                val div_tensor = torch.div(a, b)
                println("\n除法 (a / b):")
                print(div_tensor)

                // 幂运算
                val pow_tensor = torch.pow(a, Scalar(2))
                println("\n幂运算 (a ** 2):")
                print(pow_tensor)
                println("幂运算 (torch.pow(a, 2)):")
                print(pow(a, Scalar(2)))

                // 08
                val fl = arrayOf(floatArrayOf(1.0f, 2.0f), floatArrayOf(3.0f, 4.0f))
                
                val a2 = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(fl)))
                val b2 = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(5.0f, 6.0f), floatArrayOf(7.0f, 8.0f))))) 

                println("原始张量 'a2':")
                print(a2)

                // 执行就地加法
                a2.add_(b2) // a 被直接修改
                println("\na2.add_(b2) 后张量 'a2':")
                print(a2)

                // 另一个就地操作
                a2.mul_(2) // 将 'a2' 就地乘以 2
                println("\na2.mul_(2) 后张量 'a2':")
                print(a2)

                // 09
                val t = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(1.0f, 2.0f, 3.0f), floatArrayOf(4.0f, 5.0f, 6.0f))))) 
                val scalar = 10.0f

                // 加标量
                println("t + 标量:")
                print(add(t, Scalar(scalar)))

                // 乘以标量
                println("\nt * 标量:")
                print(mul(t, Scalar(scalar)))

                // 减去标量
                println("\nt - 标量:")
                print(sub(t, Scalar(scalar)))

                // 10
                val t2 = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(1.0f, 4.0f), floatArrayOf(9.0f, 16.0f))))) 

                // 平方根
                println("平方根 (torch.sqrt(t2)):")
                print(sqrt(t2))

                // 指数
                println("\n指数 (torch.exp(t2)):")
                print(exp(t2)) // e^x

                // 自然对数
                // 注意：确保对数的值为正
                val t_pos = torch.add(abs(t), Scalar(1e-6f)) // 添加小的 epsilon 以提高稳定性（如果存在零）
                println("\n自然对数 (torch.log(t_pos)):")
                print(log(t_pos))

                // 绝对值
                val t_neg = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(-1.0f, 2.0f), floatArrayOf(-3.0f, 4.0f))))) 
                println("\n绝对值 (torch.abs(t_neg)):")
                print(abs(t_neg))

                // 11
                val t3 = torch.tensor(FloatPointer(convertAnyDimFloatArrayToBuffer(arrayOf(floatArrayOf(1.0f, 2.0f, 3.0f), floatArrayOf(4.0f, 5.0f, 6.0f))))) 
                println("原始张量:")
                print(t3)

                // 所有元素的和
                val total_sum = torch.sum(t3)
                println("\n所有元素的和 (torch.sum(t3)):")
                print(total_sum)

                // 所有元素的平均值
                // 注意：平均值计算需要浮点张量
                val mean_val = torch.mean(t3.to(ScalarType.Float))
                println("所有元素的平均值 (torch.mean(t3.float())):")
                print(mean_val)

                // 最大值
                val max_val = torch.max(t3)
                println("张量中的最大值 (torch.max(t3)):")
                print(max_val)

                // 最小值
                val min_val = torch.min(t3)
                println("张量中的最小值 (torch.min(t3)):")
                print(min_val)

                // 12
                // 创建张量
                val a3 = torch.tensor(arrayOf(intArrayOf(1, 2), intArrayOf(3, 4)))
                val b3 = torch.tensor(arrayOf(intArrayOf(1, 5), intArrayOf(0, 4)))
                println("张量 'a':")
                print(a3)
                println("张量 'b':")
                print(b3)

                // 相等检查
                println("\na3 == b3:")
                print(equal(a3, b3))

                // 大于检查
                println("\na3 > b3:")
                print(gt(a3, b3))

                // 小于或等于检查
                println("\na3 <= b3:")
                print(le(a3, b3))

                // 13
                // 创建布尔张量
                val bool1 = arrayOf(booleanArrayOf(true, false), booleanArrayOf(true, true))
                val bool2 = arrayOf(booleanArrayOf(false, true), booleanArrayOf(true, false))
                val bbuf = convertAnyDimBoolArrayToBuffer(bool1)
                val bool_a = torch.tensor(BoolArrayRef(bbuf))
                val bool_b = torch.tensor(BoolPointer(convertAnyDimBoolArrayToBuffer(bool2)))

                println("布尔张量 'bool_a':")
                print(bool_a)
                println("布尔张量 'bool_b':")
                print(bool_b)

                // 逻辑与
                println("\ntorch.logical_and(bool_a, bool_b):")
                print(logical_and(bool_a, bool_b))

                // 逻辑或
                println("\ntorch.logical_or(bool_a, bool_b):")
                print(logical_or(bool_a, bool_b))

                // 逻辑非
                println("\ntorch.logical_not(bool_a):")
                print(logical_not(bool_a))

                // 19
                // 打印PyTorch版本
//                System.out.println("PyTorch Version: " + __version__());

                // 检查CUDA（GPU支持）是否可用
                if (cuda_is_available()) {
//                    System.out.println("CUDA is available. Device: " + cuda_get_device_name(0));
                    // 获取PyTorch将使用的默认设备
                    val device = Device(DeviceType.CPU)
                    println("Default device: $device")
                } else {
                    println("CUDA not available. Using CPU.")
                    val device = Device(DeviceType.CPU)
                    println("Default device: $device")
                }

                // 20
                // 从Java数组创建张量
                val data = arrayOf(intArrayOf(1, 2, 3), intArrayOf(4, 5, 6))
                val tensor_from_list2 = torch.tensor(IntPointer(convertAnyDimIntArrayToBuffer(data))).view(LongArrayRef())

                println("从数组创建的张量：")
                print(tensor_from_list2)
                println("形状: ${tensor_from_list2.sizes()}")
                println("数据类型: ${tensor_from_list2.dtype()}") // 通常默认为int64

                // 21
                val tensor_float32 = torch.tensor(IntPointer(convertAnyDimIntArrayToBuffer(data))).to(ScalarType.Float)

                println("\nfloat32数据类型的张量：")
                print(tensor_float32)
                println("形状: ${tensor_float32.sizes()}")
                println("数据类型: ${tensor_float32.dtype()}") // 现在是float32

                // 22
                val zeros_tensor2 = torch.zeros(3, 4)
                println("\n全零张量 (3x4)：")
                print(zeros_tensor2)

                // 创建一个2x2的全一张量，类型为整数
                val ones_tensor_int2 = torch.ones(2, 2).to(ScalarType.Int)
                println("\n全一张量 (2x2, int32)：")
                print(ones_tensor_int2)

                // 创建一个表示数字范围的一维张量
                val range_tensor = torch.arange(Scalar(0), Scalar(5), Scalar(1)) // 类似于Python的range函数
                println("\n范围张量 (0到4)：")
                print(range_tensor)

                // 创建一个包含随机值（0到1均匀分布）的2x3张量
                val rand_tensor21 = torch.rand(2, 3)
                println("\n随机张量 (2x3)：")
                print(rand_tensor21)

                // 23
                val a4 = torch.tensor(arrayOf(intArrayOf(1, 2), intArrayOf(3, 4))).to(ScalarType.Float)
                val b4 = torch.ones(2, 2) // 默认为float32

                println("张量 'a4'：")
                print(a4)
                println("张量 'b4'：")
                print(b4)

                // 元素级加法
                val sum_tensor2 = torch.add(a4, b4)
                println("\n元素级和 (a4 + b4)：")
                print(sum_tensor2)

                // 元素级乘法
                val prod_tensor = torch.mul(a4, b4)
                println("\n元素级积 (a4 * b4)：")
                print(prod_tensor)

                // 标量乘法
                val scalar_mult = torch.mul(a4, Scalar(3))
                println("\n标量乘法 (a4 * 3)：")
                print(scalar_mult)

                // 就地加法（修改张量'a'）
                println("\n就地加法前 'a4'：")
                print(a4)
                a4.add_(b4) // 注意就地操作的下划线后缀
                println("就地加法后 'a4' (a4.add_(b4))：")
                print(a4)

                // 矩阵乘法
                // 确保维度兼容矩阵乘法
                // 让我们创建兼容的张量：x (2x3), y (3x2)
                val x2 = torch.rand(2, 3)
                val y = torch.rand(3, 2)
                val matmul_result = torch.matmul(x2, y)
                println("\n矩阵乘法 (x @ y)：")
                println("张量 x2 的形状: ${x2.sizes()}, 张量 y 的形状: ${y.sizes()}")
                println("结果形状: ${matmul_result.sizes()}")
                print(matmul_result)

            } catch (e: Exception) {
                e.printStackTrace()
            }
        }

        fun convertAnyDimFloatArrayToBuffer(multiDimArray: Any): FloatBuffer {
            // 1. 递归展平任意维度数组
            val flatList = ArrayList<Float>()
            flattenFloatArray(multiDimArray, flatList)

            // 2. 转换为一维 float 数组
            val flatArray = FloatArray(flatList.size)
            for (i in flatList.indices) {
                flatArray[i] = flatList[i]
            }

            // 3. 创建直接内存 FloatBuffer
            return ByteBuffer
                .allocateDirect(flatArray.size * java.lang.Float.BYTES)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .put(flatArray)
        }

        /**
         * 递归展平任意维度的 float 数组
         * @param array 任意维度的数组（Object 类型接收）
         * @param flatList 存储展平后元素的列表
         */
        private fun flattenFloatArray(array: Any, flatList: MutableList<Float>) {
            if (array is FloatArray) {
                // 基础情况：一维数组，直接添加元素
                val arr = array
                for (num in arr) {
                    flatList.add(num)
                }
            } else if (array is Array<*>) {
                // 递归情况：多维数组（拆分为 Object[] 遍历）
                val arr = array
                for (element in arr) {
                    element?.let { flattenFloatArray(it, flatList) }
                }
            } else {
                throw IllegalArgumentException("输入不是有效的 float 多维数组")
            }
        }

        fun convertAnyDimIntArrayToBuffer(multiDimArray: Any): IntBuffer {
            // 1. 递归展平任意维度数组
            val flatList = ArrayList<Int>()
            flattenIntArray(multiDimArray, flatList)

            // 2. 转换为一维 int 数组
            val flatArray = IntArray(flatList.size)
            for (i in flatList.indices) {
                flatArray[i] = flatList[i]
            }

            // 3. 创建直接内存 IntBuffer
            return ByteBuffer
                .allocateDirect(flatArray.size * Integer.BYTES)
                .order(ByteOrder.nativeOrder())
                .asIntBuffer()
                .put(flatArray)
        }

        /**
         * 递归展平任意维度的 int 数组
         * @param array 任意维度的数组（Object 类型接收）
         * @param flatList 存储展平后元素的列表
         */
        private fun flattenIntArray(array: Any, flatList: MutableList<Int>) {
            if (array is IntArray) {
                // 基础情况：一维数组，直接添加元素
                val arr = array
                for (num in arr) {
                    flatList.add(num)
                }
            } else if (array is Array<*>) {
                // 递归情况：多维数组（拆分为 Object[] 遍历）
                val arr = array
                for (element in arr) {
                    element?.let { flattenIntArray(it, flatList) }
                }
            } else {
                throw IllegalArgumentException("输入不是有效的 int 多维数组")
            }
        }

        /**
         * 任意维度 boolean 数组转 ByteBuffer（等效 BoolBuffer）
         * @param multiDimArray 任意维度的 boolean 数组（如 boolean[][], boolean[][][]）
         * @return 展平后的 ByteBuffer
         */
        fun convertAnyDimBoolArrayToBuffer(multiDimArray: Any): ByteBuffer {
            // 1. 递归展平任意维度布尔数组
            val flatList = ArrayList<Boolean>()
            flattenBoolArray(multiDimArray, flatList)

            // 2. 转换为 byte 数组
            val byteArray = ByteArray(flatList.size)
            for (i in flatList.indices) {
                byteArray[i] = if (flatList[i]) 1.toByte() else 0.toByte()
            }

            // 3. 创建直接内存 ByteBuffer
            return ByteBuffer
                .allocateDirect(byteArray.size)
                .order(ByteOrder.nativeOrder())
                .put(byteArray)
        }

        /**
         * 递归展平任意维度的 boolean 数组
         * @param array 任意维度的布尔数组（Object 接收）
         * @param flatList 存储展平后元素的列表
         */
        private fun flattenBoolArray(array: Any, flatList: MutableList<Boolean>) {
            if (array is BooleanArray) {
                // 基础情况：一维布尔数组
                val arr = array
                for (b in arr) {
                    flatList.add(b)
                }
            } else if (array is Array<*>) {
                // 递归情况：多维数组（拆分为 Object[] 遍历）
                val arr = array
                for (element in arr) {
                    element?.let { flattenBoolArray(it, flatList) }
                }
            } else {
                throw IllegalArgumentException("输入不是有效的 boolean 多维数组")
            }
        }
    }
}
