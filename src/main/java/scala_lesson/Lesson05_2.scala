package scala_lesson

import lesson.{DummyDataset, PairTensorTensor}
import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch

import java.util
import java.util.stream.Collectors

// DummyDataset类实现
class DummyDataset(private val num_samples: Long) extends AutoCloseable {
  this.features = torch.randn(num_samples, 10)
  this.labels = torch.randint(0, 2, Array[Long](num_samples)).to(torch.ScalarType.Float)
  final private var features: Tensor = null
  final private var labels: Tensor = null

  def length: Long = num_samples

  def getFeatures: Tensor = features

  def getLabels: Tensor = labels

  def getItem(idx: Long) = new PairTensorTensor(features.index(idx), labels.index(idx))

  override def close(): Unit = {
    features.close()
    labels.close()
  }
}

// VariableSequenceDataset类实现
class VariableSequenceDataset(tensors: Tensor*) extends AutoCloseable {
  this.data = new util.ArrayList[Tensor]
  for (tensor <- tensors) {
    this.data.add(tensor)
  }
  final private var data: util.List[Tensor] = null

  def length: Long = data.size

  def getItem(idx: Long): PairTensorTensor = {
    val sequence = data.get(idx.toInt)
    val label = sequence.size(0)
    new PairTensorTensor(sequence, torch.tensor(label).to(torch.ScalarType.Long))
  }

  override def close(): Unit = {
    import scala.collection.JavaConversions.*
    for (tensor <- data) {
      tensor.close()
    }
  }
}

// SyntheticDataset类实现
class SyntheticDataset(private val features: Tensor, private val labels: Tensor) extends AutoCloseable {
  // 基本检查，确保特征和标签具有相同的样本数量
  if (features.size(0) != labels.size(0)) throw new IllegalArgumentException("特征和标签的样本数量必须一致")

  def length: Long = features.size(0)

  def getItem(idx: Long) = new PairTensorTensor(features.index(idx), labels.index(idx))

  override def close(): Unit = {
    features.close()
    labels.close()
  }
}

// 辅助类：用于存储特征和标签对
class PairTensorTensor(private val feature: Tensor, private val label: Tensor) extends AutoCloseable {
  def getFeature: Tensor = feature

  def getLabel: Tensor = label

  override def close(): Unit = {
    feature.close()
    label.close()
  }
}

// 自定义collate函数的Java实现（由于javacpp-pytorch的限制，可能需要在DataLoader中使用不同的方式）
object CollateFunctions {
  def padCollate(batch: util.List[PairTensorTensor]): PairTensorTensor = {
    // 分离序列和标签
    val sequences = batch.stream.map(scala_lesson.PairTensorTensor.getFeature).collect(Collectors.toList)
    val labels = batch.stream.map(scala_lesson.PairTensorTensor.getLabel).collect(Collectors.toList)
    // 将序列填充到批次中最长序列的长度
    // 注意：javacpp-pytorch可能没有直接的pad_sequence方法，这里使用简化实现
    // 实际应用中可能需要手动实现padding
    val padded_sequences = torch.cat(sequences.toArray(new Array[Tensor](0)))
    // 堆叠标签
    val labels_tensor = torch.cat(labels.toArray(new Array[Tensor](0)))
    new PairTensorTensor(padded_sequences, labels_tensor)
  }
}

object Lesson05_2 {
  def main(args: Array[String]): Unit = {
    try {
      val scope = new PointerScope
      try {
        // 示例1：bincount使用
        val input = torch.randint(0, 8, Array[Long](5), torch.torch_int64)
        val weights = torch.linspace(0, 1, 5)
        val inBin = torch.bincount(input, weights)
        System.out.println("bincount result:")
        System.out.println(inBin)
        // 关闭临时张量
        input.close()
        weights.close()
        inBin.close()
        // 01: 实例化数据集和DataLoader
        try {
          val dataset = new DummyDataset(105)
          val dataset2 = new DummyDataset(105)
          try {
            System.out.println("\nDataset size: " + dataset.length)
            // 02: DataLoader with drop_last=True
            // 注意：javacpp-pytorch可能没有直接的DataLoader实现，这里使用简化的批量处理
            System.out.println("\n--- DataLoader with drop_last=True ---")
            val batchSize = 32
            val numBatches = dataset.length / batchSize
            for (i <- 0 until numBatches) {
              val startIdx = i * batchSize
              val endIdx = startIdx + batchSize
              val batchFeatures = dataset.getFeatures.slice(0, startIdx, endIdx)
              val batchLabels = dataset.getLabels.slice(0, startIdx, endIdx)
              System.out.println("Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes + ", Labels shape=" + batchLabels.sizes)
              // 关闭批次张量
              batchFeatures.close()
              batchLabels.close()
            }
            // 03: 多进程数据加载（javacpp-pytorch可能不支持，这里使用单进程模拟）
            System.out.println("\nbegin num worker....")
            System.out.println("build dataloader success....")
            for (i <- 0 until numBatches) {
              val startIdx = i * batchSize
              val endIdx = startIdx + batchSize
              val batchFeatures = dataset2.getFeatures.slice(0, startIdx, endIdx)
              val batchLabels = dataset2.getLabels.slice(0, startIdx, endIdx)
              System.out.println("how fast loader...")
              System.out.println("kk Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes + ", Labels shape=" + batchLabels.sizes)
              // 关闭批次张量
              batchFeatures.close()
              batchLabels.close()
            }
            // 04: GPU优化数据加载（如果有GPU可用）
            System.out.println("\n--- GPU optimized loader ---")
            for (i <- 0 until 2) { // 只显示前2个批次
              val startIdx = i * batchSize
              val endIdx = startIdx + batchSize
              val batchFeatures = dataset.getFeatures.slice(0, startIdx, endIdx)
              val batchLabels = dataset.getLabels.slice(0, startIdx, endIdx)
              System.out.println("read features " + batchFeatures.sizes)
              // 如果有GPU可用，可以将张量移动到GPU
              // if (torch.cuda.is_available()) {
              //     batchFeatures = batchFeatures.to(torch.device(torch.CUDA));
              //     batchLabels = batchLabels.to(torch.device(torch.CUDA));
              // }
              // 关闭批次张量
              batchFeatures.close()
              batchLabels.close()
            }
          } finally {
            if (dataset != null) dataset.close()
            if (dataset2 != null) dataset2.close()
          }
        }
        // 05: 加权随机采样
        System.out.println("\n--- Weighted Random Sampling ---")
        // 为每个样本计算权重
        val targetsList = util.List.of(900L, 100L)
        val tt = torch.tensor(targetsList).to(torch.ScalarType.Long).reshape(1)
        System.out.println("tt shape: " + tt.sizes)
        val class_counts = torch.bincount(tt)
        val num_samples = targetsList.size
        val sample_weightList = new util.ArrayList[Tensor]
        import scala.collection.JavaConversions.*
        for (t <- targetsList) {
          val t1 = torch.div(torch.tensor(1.0), class_counts.index(t.intValue))
          sample_weightList.add(t1)
        }
        val sample_weights = torch.cat(sample_weightList.toArray(new Array[Tensor](0)))
        // 创建采样器（javacpp-pytorch可能没有直接的WeightedRandomSampler实现）
        System.out.println("Sample weights: " + sample_weights)
        // 关闭临时张量
        tt.close()
        class_counts.close()
        sample_weights.close()
        import scala.collection.JavaConversions.*
        for (t <- sample_weightList) {
          t.close()
        }
      } catch {
        case e: Exception =>
          e.printStackTrace()
      } finally if (scope != null) scope.close()
    }
  }
}