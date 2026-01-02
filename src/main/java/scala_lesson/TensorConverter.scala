package scala_lesson

import org.bytedeco.javacpp.*
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch

import java.lang.reflect.Array
import scala.collection.mutable.ListBuffer

object TensorConverter {

  def main(args: Array[String]): Unit = {
    // 1. 测试 3D Float
    val floatData = Array(
      Array(
        Array(1.0f, 2.0f),
        Array(3.0f, 4.0f)
      ),
      Array(
        Array(5.0f, 6.0f),
        Array(7.0f, 8.0f)
      )
    )
    val tFloat = TensorConverter.toTensor(floatData)
    println("Float Tensor:")
    println(tFloat)
    // 输出应为 [2, 2, 2] 的 tensor

    // 2. 测试 2D Boolean (会自动转为 Bool 类型)
    val boolData = Array(
      Array(true, false),
      Array(false, true)
    )
    val tBool = TensorConverter.toTensor(boolData)
    println("Bool Tensor:")
    println(tBool)
    println("Dtype: " + tBool.dtype())
    // 输出应为 [2, 2]，dtype 为 Bool

    // 3. 测试 4D Int
    val intData = Array.ofDim[Int](2, 2, 2, 2)
    // ... 填充数据 ...
    val tInt = TensorConverter.toTensor(intData)
    println("Int Tensor Shape: " + tInt.shape().mkString("[", ", ", "]"))
  }

  /**
   * 通用入口：将任意维度的 Java 数组转换为 PyTorch Tensor
   * 支持类型：int, long, float, double, short, byte, boolean
   *
   * @param data 多维数组对象 (e.g. float[][], int[][][][])
   * @return 对应 shape 和 dtype 的 Tensor
   */
  def toTensor(data: Any): Tensor = {
    if (data == null || !data.getClass.isArray) {
      throw new IllegalArgumentException("Input data must be a Java array.")
    }

    // 1. 获取数组的 Shape 和总元素数量
    val shapeList = new ListBuffer[Long]()
    getShape(data, shapeList)
    val shape = shapeList.toArray
    var totalElements = 1L
    shape.foreach { s => totalElements *= s }

    // 2. 获取底层元素类型
    val componentType = getRootComponentType(data.getClass)

    // 3. 根据类型进行分发处理
    componentType match {
      case Float.TYPE | classOf[Float] =>
        val flat = new Array[Float](totalElements.toInt)
        flattenFloat(data, flat, Array(0))
        torch.tensor(new FloatPointer(flat)).view(shape)

      case Int.TYPE | classOf[Int] =>
        val flat = new Array[Int](totalElements.toInt)
        flattenInt(data, flat, Array(0))
        torch.tensor(new IntPointer(flat)).view(shape)

      case Double.TYPE | classOf[Double] =>
        val flat = new Array[Double](totalElements.toInt)
        flattenDouble(data, flat, Array(0))
        torch.tensor(new DoublePointer(flat)).view(shape)

      case Long.TYPE | classOf[Long] =>
        val flat = new Array[Long](totalElements.toInt)
        flattenLong(data, flat, Array(0))
        torch.tensor(new LongPointer(flat)).view(shape)

      case Byte.TYPE | classOf[Byte] =>
        val flat = new Array[Byte](totalElements.toInt)
        flattenByte(data, flat, Array(0))
        torch.tensor(new BytePointer(flat)).view(shape)

      case Short.TYPE | classOf[Short] =>
        val flat = new Array[Short](totalElements.toInt)
        flattenShort(data, flat, Array(0))
        torch.tensor(new ShortPointer(flat)).view(shape)

      case Boolean.TYPE | classOf[Boolean] =>
        // 特殊处理 Boolean：转换为 Byte (0/1) 并指定 kBool
        val flat = new Array[Byte](totalElements.toInt)
        flattenBoolean(data, flat, Array(0))

        // 方法 A: 先生成 Byte Tensor，再 cast (推荐，比较稳妥)
        val byteTensor = torch.tensor(new BytePointer(flat))
        byteTensor.to(torch.ScalarType.Bool).view(shape)

      case classOf[String] =>
        throw new UnsupportedOperationException(
          "Direct String array to Tensor conversion is not supported in LibTorch C++ API. " +
            "Please tokenize your strings into integers (longs) or encode them as UTF-8 bytes first."
        )

      case _ =>
        throw new IllegalArgumentException(s"Unsupported data type: ${componentType.getName}")
    }
  }

  // ==========================================================
  //                 私有辅助方法：递归展平
  //   使用 Array[Int] index 包装器来在递归中保持计数，避免 ListBuffer 装箱
  // ==========================================================

  private def flattenFloat(array: Any, flat: Array[Float], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Float] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenFloat(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenInt(array: Any, flat: Array[Int], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Int] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenInt(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenDouble(array: Any, flat: Array[Double], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Double] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenDouble(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenLong(array: Any, flat: Array[Long], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Long] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenLong(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenShort(array: Any, flat: Array[Short], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Short] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenShort(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenByte(array: Any, flat: Array[Byte], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Byte] =>
        System.arraycopy(arr, 0, flat, index(0), arr.length)
        index(0) += arr.length
      case arr: Array[_] =>
        arr.foreach { o => flattenByte(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  private def flattenBoolean(array: Any, flat: Array[Byte], index: Array[Int]): Unit = {
    array match {
      case arr: Array[Boolean] =>
        arr.foreach { b =>
          flat(index(0)) = if (b) 1.toByte else 0.toByte
          index(0) += 1
        }
      case arr: Array[_] =>
        arr.foreach { o => flattenBoolean(o, flat, index) }
      case _ =>
        throw new IllegalArgumentException("Unexpected array type")
    }
  }

  // ==========================================================
  //                 私有辅助方法：Shape 计算
  // ==========================================================

  private def getShape(array: Any, shape: ListBuffer[Long]): Unit = {
    if (array.getClass.isArray) {
      shape += Array.getLength(array).toLong
      if (Array.getLength(array) > 0) {
        // 递归检查第一个元素来确定下一维的长度
        // 假设数组是规则的（即每一行的长度相同）
        getShape(Array.get(array, 0), shape)
      }
    }
  }

  private def getRootComponentType(arrayClass: Class[_]): Class[_] = {
    var `type` = arrayClass
    while (`type`.isArray) {
      `type` = `type`.getComponentType
    }
    `type`
  }
}
