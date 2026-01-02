package kotlin_lesson

import org.bytedeco.pytorch.Tensor
import org.bytedeco.pytorch.global.torch
import java.util.Arrays

object TensorConverter {

    @JvmStatic
    fun main(args: java.lang.reflect.Array<String>) {
        // 1. 测试 3D Float
        val floatData = arrayOf(
            arrayOf(
                floatArrayOf(1.0f, 2.0f),
                floatArrayOf(3.0f, 4.0f)
            ),
            arrayOf(
                floatArrayOf(5.0f, 6.0f),
                floatArrayOf(7.0f, 8.0f)
            )
        )
        val tFloat = toTensor(floatData)
        println("Float Tensor:")
        println(tFloat)
        // 输出应为 [2, 2, 2] 的 tensor

        // 2. 测试 2D Boolean (会自动转为 Bool 类型)
        val boolData = arrayOf(
            booleanArrayOf(true, false),
            booleanArrayOf(false, true)
        )
        val tBool = toTensor(boolData)
        println("Bool Tensor:")
        println(tBool)
        println("Dtype: " + tBool.dtype())
        // 输出应为 [2, 2]，dtype 为 Bool

        // 3. 测试 4D Int
        val intData = Array(2) { Array(2) { Array(2) { IntArray(2) } } }
        // ... 填充数据 ...
        val tInt = toTensor(intData)
        println("Int Tensor Shape: " + Arrays.toString(tInt.shape()))
    }

    /**
     * 通用入口：将任意维度的 Java 数组转换为 PyTorch Tensor
     * 支持类型：int, long, float, double, short, byte, boolean
     *
     * @param data 多维数组对象 (e.g. float[][], int[][][][])
     * @return 对应 shape 和 dtype 的 Tensor
     */
    @JvmStatic
    fun toTensor(data: Any): Tensor {
        if (data == null || !data.javaClass.isArray) {
            throw IllegalArgumentException("Input data must be a Java array.")
        }

        // 1. 获取数组的 Shape 和总元素数量
        val shapeList = mutableListOf<Long>()
        getShape(data, shapeList)
        val shape = shapeList.toLongArray()
        var totalElements = 1
        for (s in shape) {
            totalElements *= s.toInt()
        }

        // 2. 获取底层元素类型
        val componentType = getRootComponentType(data.javaClass)

        // 3. 根据类型进行分发处理
        when (componentType) {
            Float::class.javaPrimitiveType, Float::class.java -> {
                val flat = FloatArray(totalElements)
                flattenFloat(data, flat, IntArray(1))
                return torch.tensor(FloatPointer(flat)).view(shape)
            }
            Int::class.javaPrimitiveType, Int::class.java -> {
                val flat = IntArray(totalElements)
                flattenInt(data, flat, IntArray(1))
                return torch.tensor(IntPointer(flat)).view(shape)
            }
            Double::class.javaPrimitiveType, Double::class.java -> {
                val flat = DoubleArray(totalElements)
                flattenDouble(data, flat, IntArray(1))
                return torch.tensor(DoublePointer(flat)).view(shape)
            }
            Long::class.javaPrimitiveType, Long::class.java -> {
                val flat = LongArray(totalElements)
                flattenLong(data, flat, IntArray(1))
                return torch.tensor(LongPointer(flat)).view(shape)
            }
            Byte::class.javaPrimitiveType, Byte::class.java -> {
                val flat = ByteArray(totalElements)
                flattenByte(data, flat, IntArray(1))
                return torch.tensor(BytePointer(flat)).view(shape)
            }
            Short::class.javaPrimitiveType, Short::class.java -> {
                val flat = ShortArray(totalElements)
                flattenShort(data, flat, IntArray(1))
                return torch.tensor(ShortPointer(flat)).view(shape)
            }
            Boolean::class.javaPrimitiveType, Boolean::class.java -> {
                // 特殊处理 Boolean：转换为 Byte (0/1) 并指定 kBool
                val flat = ByteArray(totalElements)
                flattenBoolean(data, flat, IntArray(1))

                // 方法 A: 先生成 Byte Tensor，再 cast (推荐，比较稳妥)
                val byteTensor = torch.tensor(BytePointer(flat))
                return byteTensor.to(torch.ScalarType.Bool).view(shape)
            }
            String::class.java -> {
                throw UnsupportedOperationException(
                    "Direct String array to Tensor conversion is not supported in LibTorch C++ API. " +
                            "Please tokenize your strings into integers (longs) or encode them as UTF-8 bytes first."
                )
            }
            else -> {
                throw IllegalArgumentException("Unsupported data type: " + componentType.name)
            }
        }
    }

    // ==========================================================
    //                 私有辅助方法：递归展平
    //   使用 int[] index 包装器来在递归中保持计数，避免 ArrayList 装箱
    // ==========================================================

    private fun flattenFloat(array: Any, flat: FloatArray, index: IntArray) {
        when (array) {
            is FloatArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenFloat(o!!, flat, index)
            }
        }
    }

    private fun flattenInt(array: Any, flat: IntArray, index: IntArray) {
        when (array) {
            is IntArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenInt(o!!, flat, index)
            }
        }
    }

    private fun flattenDouble(array: Any, flat: DoubleArray, index: IntArray) {
        when (array) {
            is DoubleArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenDouble(o!!, flat, index)
            }
        }
    }

    private fun flattenLong(array: Any, flat: LongArray, index: IntArray) {
        when (array) {
            is LongArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenLong(o!!, flat, index)
            }
        }
    }

    private fun flattenShort(array: Any, flat: ShortArray, index: IntArray) {
        when (array) {
            is ShortArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenShort(o!!, flat, index)
            }
        }
    }

    private fun flattenByte(array: Any, flat: ByteArray, index: IntArray) {
        when (array) {
            is ByteArray -> {
                System.arraycopy(array, 0, flat, index[0], array.size)
                index[0] += array.size
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenByte(o!!, flat, index)
            }
        }
    }

    private fun flattenBoolean(array: Any, flat: ByteArray, index: IntArray) {
        when (array) {
            is BooleanArray -> {
                for (b in array) {
                    flat[index[0]++] = if (b) 1.toByte() else 0.toByte()
                }
            }
            is java.lang.reflect.Array<*> -> {
                for (o in array) flattenBoolean(o!!, flat, index)
            }
        }
    }

    // ==========================================================
    //                 私有辅助方法：Shape 计算
    // ==========================================================

    private fun getShape(array: Any, shape: MutableList<Long>) {
        if (array.javaClass.isArray) {
            shape.add(java.lang.reflect.Array.getLength(array).toLong())
            if (java.lang.reflect.Array.getLength(array) > 0) {
                // 递归检查第一个元素来确定下一维的长度
                // 假设数组是规则的（即每一行的长度相同）
                getShape(java.lang.reflect.Array.get(array, 0), shape)
            }
        }
    }

    private fun getRootComponentType(arrayClass: Class<*>): Class<*> {
        var type = arrayClass
        while (type.isArray) {
            type = type.componentType
        }
        return type
    }
}