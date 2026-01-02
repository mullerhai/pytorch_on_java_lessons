package scala_lesson

import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch.*

import java.util.Random

object Lesson05 {
  // SimpleCustomDataset 自定义数据集实现
  class SimpleCustomDataset(featureData: Array[Array[Double]], labelData: Array[Int]) extends AutoCloseable {
    // 确保特征和标签的长度相同
    if (featureData.length != labelData.length) throw new IllegalArgumentException("特征和标签的长度必须相同。")
    this.length = featureData.length
    // 将Java数组转换为PyTorch张量
    features = createFeatureTensor(featureData)
    targets = createLabelTensor(labelData)
    final private var features: Tensor = null
    final private var targets: Tensor = null
    final private var length = 0L

    // 创建特征张量
    private def createFeatureTensor(featureData: Array[Array[Double]]) = {
      val numSamples = featureData.length
      val numFeatures = featureData(0).length
      // 将二维数组转换为一维数组
      val flatData = new Array[Double](numSamples * numFeatures)
      for (i <- 0 until numSamples) {
        System.arraycopy(featureData(i), 0, flatData, i * numFeatures, numFeatures)
      }
      // 创建张量
      tensor(flatData, new LongArrayRef(numSamples, numFeatures)).to(ScalarType.Float)
    }

    // 创建标签张量
    private def createLabelTensor(labelData: Array[Int]) = {
      val longLabels = new Array[Long](labelData.length)
      for (i <- 0 until labelData.length) {
        longLabels(i) = labelData(i)
      }
      tensor(longLabels, new LongArrayRef(labelData.length)).to(ScalarType.Long)
    }

    // 获取数据集大小
    def length: Long = length

    // 获取指定索引的样本
    def getItem(idx: Int): Example = {
      if (idx < 0 || idx >= length) throw new IndexOutOfBoundsException("索引超出范围: " + idx)
      // 提取单个特征和标签
      val feature = features.index(new LongArrayRef(idx))
      val target = targets.index(new LongArrayRef(idx))
      new Example(feature, target)
    }

    // 实现AutoCloseable接口，释放资源
    override def close(): Unit = {
      features.close()
      targets.close()
    }
  }

  // 简单的数据加载器辅助类
  class SimpleDataLoader(private val dataset: Lesson05.SimpleCustomDataset, private val batchSize: Int, shuffle: Boolean) extends AutoCloseable {
    this.random = if (shuffle) new Random
    else null
    final private var random: Random = null

    // 获取批次迭代器
    def iterator = new Lesson05.SimpleDataLoader#BatchIterator

    // 批次迭代器类
    class BatchIterator {
      // 创建索引数组
      indices = new Array[Int](dataset.length.toInt)
      for (i <- 0 until indices.length) {
        indices(i) = i
      }
      // 如果需要随机打乱
      if (random != null) shuffleIndices()
      private var currentIndex = 0
      final private var indices: Array[Int] = null

      // 打乱索引
      private def shuffleIndices(): Unit = {
        for (i <- indices.length - 1 until 0 by -1) {
          val j = random.nextInt(i + 1)
          val temp = indices(i)
          indices(i) = indices(j)
          indices(j) = temp
        }
      }

      // 是否还有下一个批次
      def hasNext: Boolean = currentIndex < dataset.length

      // 获取下一个批次
      def next: Example = {
        if (!hasNext) throw new IllegalStateException("没有更多批次")
        // 计算当前批次的大小
        val currentBatchSize = Math.min(batchSize, dataset.length.toInt - currentIndex)
        // 创建批次特征和标签
        var batchFeatures: Tensor = null
        var batchLabels: Tensor = null
        try {
          // 获取第一个样本以确定形状
          val firstExample = dataset.getItem(indices(currentIndex))
          val featureShape = new Array[Long](firstExample.data.dimensions)
          for (i <- 0 until featureShape.length) {
            featureShape(i) = firstExample.data.size(i)
          }
          // 创建批次特征张量（增加批次维度）
          val batchFeatureShape = new Array[Long](featureShape.length + 1)
          batchFeatureShape(0) = currentBatchSize
          System.arraycopy(featureShape, 0, batchFeatureShape, 1, featureShape.length)
          batchFeatures = zeros(new LongArrayRef(batchFeatureShape)).to(ScalarType.Float)
          // 创建批次标签张量
          batchLabels = zeros(new LongArrayRef(currentBatchSize)).to(ScalarType.Long)
          // 填充批次
          for (i <- 0 until currentBatchSize) {
            val example = dataset.getItem(indices(currentIndex + i))
            val feature = example.data
            val label = example.target
            // 将特征复制到批次中
            val batchSlice = batchFeatures.slice(0, new LongOptional(i), new LongOptional(i + 1), new LongOptional(1))
            batchSlice.copy_(feature)
            batchSlice.close()
            // 将标签复制到批次中
            batchLabels.slice(0, new LongOptional(i), new LongOptional(i + 1), new LongOptional(1)).copy_(label)
            feature.close()
            label.close()
          }
          currentIndex += currentBatchSize
        } catch {
          case e: Exception =>
            if (batchFeatures != null) batchFeatures.close()
            if (batchLabels != null) batchLabels.close()
            throw e
        }
        new Example(batchFeatures, batchLabels)
      }
    }

    // 实现AutoCloseable接口
    override def close(): Unit = {

      // 数据集由外部管理，这里不关闭
    }
  }

  @throws[Exception]
  def main(args: Array[String]): Unit = {
    /* try to use MKL when available */
    System.setProperty("org.bytedeco.openblas.load", "mkl")
    // 01 - 示例用法
    System.out.println("=== 01 - 自定义数据集示例 ===")
    // 样本数据（随机生成）
    val numSamples = 100
    val numFeatures = 10
    // 生成特征数据
    val featuresData = generateRandomFeatures(numSamples, numFeatures)
    // 生成标签数据（0-4的随机整数）
    val labelsData = generateRandomLabels(numSamples, 5)
    // 创建自定义数据集实例
    try {
      val myDataset = new Lesson05.SimpleCustomDataset(featuresData, labelsData)
      try {
        // 访问数据集属性和元素
        System.out.println("数据集大小: " + myDataset.length)
        // 获取第一个样本
        val firstSample = myDataset.getItem(0)
        val featureSample = firstSample.data
        val labelSample = firstSample.target
        System.out.println("\n第一个样本特征:")
        System.out.println(featureSample)
        System.out.println("第一个样本形状: " + shapeToString(featureSample.sizes))
        System.out.println("第一个样本标签: " + labelSample)
        // 获取第十个样本
        val tenthSample = myDataset.getItem(9)
        val tenthFeatureSample = tenthSample.data
        val tenthLabelSample = tenthSample.target
        System.out.println("\n第十个样本特征:")
        System.out.println(tenthFeatureSample)
        System.out.println("第十个样本形状: " + shapeToString(tenthFeatureSample.sizes))
        System.out.println("第十个样本标签: " + tenthLabelSample)
        // 清理资源
        firstSample.close()
        featureSample.close()
        labelSample.close()
        tenthSample.close()
        tenthFeatureSample.close()
        tenthLabelSample.close()
        // 使用简单的数据加载器
        System.out.println("\n=== 使用简单的数据加载器 ===")
        try {
          val dataLoader = new Lesson05.SimpleDataLoader(myDataset, 16, true)
          try {
            val iterator = dataLoader.iterator
            var batchIndex = 0
            while (iterator.hasNext) {
              val batch = iterator.next
              val batchFeatures = batch.data
              val batchLabels = batch.target
              System.out.println("\n批次 " + batchIndex + ":")
              System.out.println("特征形状: " + shapeToString(batchFeatures.sizes))
              System.out.println("标签形状: " + shapeToString(batchLabels.sizes))
              batchIndex += 1
              // 清理资源
              batch.close()
              batchFeatures.close()
              batchLabels.close()
            }
          } finally if (dataLoader != null) dataLoader.close()
        }
      } finally if (myDataset != null) myDataset.close()
    }
  }

  // 生成随机特征数据
  private def generateRandomFeatures(numSamples: Int, numFeatures: Int) = {
    val features = new Array[Array[Double]](numSamples, numFeatures)
    val random = new Random
    for (i <- 0 until numSamples) {
      for (j <- 0 until numFeatures) {
        features(i)(j) = random.nextGaussian // 正态分布随机数
      }
    }
    features
  }

  // 生成随机标签数据
  private def generateRandomLabels(numSamples: Int, numClasses: Int) = {
    val labels = new Array[Int](numSamples)
    val random = new Random
    for (i <- 0 until numSamples) {
      labels(i) = random.nextInt(numClasses)
    }
    labels
  }

  // 辅助方法：将张量大小转换为字符串
  private def shapeToString(sizes: LongArrayRef) = {
    val sb = new lang.StringBuilder("[")
    var i = 0
    while (i < sizes.size) {
      if (i > 0) sb.append(", ")
      sb.append(sizes.get(i))
      i += 1
    }
    sb.append("]")
    sb.toString
  }
}