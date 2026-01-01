import java.io.*
import scala.reflect.ClassTag
import scala.util.{Failure, Success, Try}

/**
 * 仿 Sklearn 的 LabelEncoder 实现 (Scala 3)
 *
 * @tparam T 输入标签的类型 (如 String, Int)，需要支持排序和类标签
 */
class LabelEncoder[T](using Ordering[T], ClassTag[T]) extends Serializable {

  // 存储标签对应关系的内部状态
  // classes_ 对应 sklearn 中的 classes_ 属性，存储唯一的标签数组
  private var _classes: Option[Array[T]] = None

  // 为了加速 transform，使用 Map 存储 标签 -> 索引 的映射
  private var _labelToIndex: Option[Map[T, Int]] = None

  /**
   * 获取训练后的标签列表
   */
  def classes: Array[T] = _classes.getOrElse(throw new IllegalStateException("LabelEncoder instance is not fitted yet."))

  /**
   * Fit label encoder.
   * 读取输入序列，去重并排序，建立索引映射。
   */
  def fit(y: Seq[T]): this.type = {
    val distinctSorted = y.distinct.sorted.toArray
    _classes = Some(distinctSorted)
    _labelToIndex = Some(distinctSorted.zipWithIndex.toMap)
    this
  }

  /**
   * Fit label encoder and return encoded labels.
   */
  def fit_transform(y: Seq[T]): Array[Int] = {
    fit(y)
    transform(y)
  }

  /**
   * Transform labels to normalized encoding.
   * 将标签序列转换为数字索引序列。
   */
  def transform(y: Seq[T]): Array[Int] = {
    checkFitted()
    val map = _labelToIndex.get
    y.map { label =>
      map.get(label) match {
        case Some(index) => index
        case None => throw new NoSuchElementException(s"Encountered unknown label: '$label'. It was not seen during fit.")
      }
    }.toArray
  }

  /**
   * Transform labels back to original encoding.
   * 将数字索引序列反转回原始标签 (逆向转换)。
   */
  def inverse_transform(y: Seq[Int]): Array[T] = {
    checkFitted()
    val cls = _classes.get
    y.map { index =>
      if (index >= 0 && index < cls.length) {
        cls(index)
      } else {
        throw new IndexOutOfBoundsException(s"Index $index is out of bounds for the number of classes (${cls.length}).")
      }
    }.toArray
  }

  /**
   * 检查模型是否已经训练 (fit)
   */
  private def checkFitted(): Unit = {
    if (_classes.isEmpty || _labelToIndex.isEmpty) {
      throw new IllegalStateException("LabelEncoder instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator.")
    }
  }
}

/**
 * 伴生对象，用于处理模型的序列化 (保存与加载)
 */
object LabelEncoderUtils {

  /**
   * 将 LabelEncoder 模型保存到磁盘文件
   */
  def saveModel[T](model: LabelEncoder[T], filePath: String): Unit = {
    val file = new File(filePath)
    // 确保父目录存在
    if (file.getParentFile != null) file.getParentFile.mkdirs()

    val fos = new FileOutputStream(file)
    val oos = new ObjectOutputStream(fos)
    try {
      oos.writeObject(model)
      println(s"✅ 模型已成功保存至: $filePath")
    } finally {
      oos.close()
      fos.close()
    }
  }

  /**
   * 从磁盘文件加载 LabelEncoder 模型
   */
  def loadModel[T](filePath: String): LabelEncoder[T] = {
    val fis = new FileInputStream(filePath)
    val ois = new ObjectInputStream(fis)
    try {
      val model = ois.readObject().asInstanceOf[LabelEncoder[T]]
      println(s"✅ 模型已成功从 $filePath 加载")
      model
    } catch {
      case e: Exception =>
        throw new IOException(s"Failed to load model from $filePath", e)
    } finally {
      ois.close()
      fis.close()
    }
  }
}

// ==========================================
// 测试与演示代码 (Main)
// ==========================================
@main def demoLabelEncoder(): Unit = {
  println("--- 1. 初始化与训练 ---")
  // 创建一个 String 类型的 Encoder
  val encoder = new LabelEncoder[String]()
  val trainData = Seq("paris", "paris", "tokyo", "amsterdam")

  encoder.fit(trainData)
  println(s"Classes found: ${encoder.classes.mkString(", ")}") // 应输出: amsterdam, paris, tokyo

  println("\n--- 2. 转换 (Transform) ---")
  val testData = Seq("tokyo", "amsterdam", "paris")
  val encoded = encoder.transform(testData)
  println(s"Input: ${testData.mkString(", ")}")
  println(s"Encoded: ${encoded.mkString(", ")}") // amsterdam=0, paris=1, tokyo=2 -> 应该输出 2, 0, 1

  println("\n--- 3. 序列化 (保存模型) ---")
  val modelPath = "./models/label_encoder.bin"
  LabelEncoderUtils.saveModel(encoder, modelPath)

  println("\n--- 4. 反序列化 (加载模型) 并继续预测 ---")
  // 模拟在一个新的进程中加载
  val loadedEncoder: LabelEncoder[String] = LabelEncoderUtils.loadModel[String](modelPath)

  val newData = Seq("paris", "paris", "amsterdam")
  val newEncoded = loadedEncoder.transform(newData)
  println(s"New Data Encoded by Loaded Model: ${newEncoded.mkString(", ")}")

  println("\n--- 5. 逆向转换 (Inverse Transform) ---")
  // 将数字转回标签
  val indicesToRestore = Seq(2, 0, 0, 1)
  val restoredLabels = loadedEncoder.inverse_transform(indicesToRestore)
  println(s"Indices: ${indicesToRestore.mkString(", ")}")
  println(s"Restored: ${restoredLabels.mkString(", ")}")

  println("\n--- 6. 异常测试 (可选) ---")
  try {
    loadedEncoder.transform(Seq("london")) // london 未在训练集中
  } catch {
    case e: Exception => println(s"捕获预期异常: ${e.getMessage}")
  }
}