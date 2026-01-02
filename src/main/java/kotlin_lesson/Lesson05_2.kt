package lesson

import org.bytedeco.javacpp.PointerScope
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch.*
import java.util.*
import java.util.stream.Collectors

// DummyDataset类实现
class DummyDataset(private val numSamples: Long) : AutoCloseable {
    private val features: Tensor
    private val labels: Tensor

    init {
        this.features = torch.randn(numSamples, 10)
        this.labels = torch.randint(0, 2, LongArrayRef(numSamples)).to(ScalarType.Float)
    }

    fun length(): Long {
        return numSamples
    }

    fun getFeatures(): Tensor {
        return features
    }

    fun getLabels(): Tensor {
        return labels
    }

    fun getItem(idx: Long): scala_lesson.PairTensorTensor {
        return scala_lesson.PairTensorTensor(features.index(idx), labels.index(idx))
    }

    override fun close() {
        features.close()
        labels.close()
    }
}

// VariableSequenceDataset类实现
class VariableSequenceDataset(vararg tensors: Tensor) : AutoCloseable {
    private val data: MutableList<Tensor> = ArrayList()

    init {
        for (tensor in tensors) {
            this.data.add(tensor)
        }
    }

    fun length(): Long {
        return data.size.toLong()
    }

    fun getItem(idx: Long): scala_lesson.PairTensorTensor {
        val sequence = data[idx.toInt()]
        val label = sequence.size(0)
        return scala_lesson.PairTensorTensor(sequence, torch.tensor(label).to(ScalarType.Long))
    }

    override fun close() {
        for (tensor in data) {
            tensor.close()
        }
    }
}

// SyntheticDataset类实现
class SyntheticDataset(private val features: Tensor, private val labels: Tensor) : AutoCloseable {
    init {
        // 基本检查，确保特征和标签具有相同的样本数量
        if (features.size(0) != labels.size(0)) {
            throw IllegalArgumentException("特征和标签的样本数量必须一致")
        }
    }

    fun length(): Long {
        return features.size(0)
    }

    fun getItem(idx: Long): scala_lesson.PairTensorTensor {
        return scala_lesson.PairTensorTensor(features.index(idx), labels.index(idx))
    }

    override fun close() {
        features.close()
        labels.close()
    }
}

// 辅助类：用于存储特征和标签对
class PairTensorTensor(private val feature: Tensor, private val label: Tensor) : AutoCloseable {
    fun getFeature(): Tensor {
        return feature
    }

    fun getLabel(): Tensor {
        return label
    }

    override fun close() {
        feature.close()
        label.close()
    }
}

// 自定义collate函数的Kotlin实现
object CollateFunctions {
    fun padCollate(batch: List<scala_lesson.PairTensorTensor>): scala_lesson.PairTensorTensor {
        // 分离序列和标签
        val sequences = batch.stream()
                .map(scala_lesson.PairTensorTensor::getFeature)
                .collect(Collectors.toList())
        val labels = batch.stream()
                .map(scala_lesson.PairTensorTensor::getLabel)
                .collect(Collectors.toList())

        // 将序列填充到批次中最长序列的长度
        // 注意：javacpp-pytorch可能没有直接的pad_sequence方法，这里使用简化实现
        // 实际应用中可能需要手动实现padding
        val padded_sequences = torch.cat(sequences.toTypedArray())

        // 堆叠标签
        val labels_tensor = torch.cat(labels.toTypedArray())

        return scala_lesson.PairTensorTensor(padded_sequences, labels_tensor)
    }
}

object Lesson05_2 {
    @JvmStatic
    fun main(args: Array<String>) {
        try {
            PointerScope().use { scope ->
                // 示例1：bincount使用
                var input = torch.randint(0, 8, LongArrayRef(5), ScalarType.Long)
                var weights = torch.linspace(0.0, 1.0, 5)
                var inBin = torch.bincount(input, weights)
                println("bincount result:")
                println(inBin)

                // 关闭临时张量
                input.close()
                weights.close()
                inBin.close()

                // 01: 实例化数据集和DataLoader
                try {
                    scala_lesson.DummyDataset(dataset = scala_lesson.DummyDataset(105)).use { dataset ->
                        scala_lesson.DummyDataset(dataset2 = scala_lesson.DummyDataset(105)).use { dataset2 ->
                            println("\nDataset size: " + dataset.length())

                            // 02: DataLoader with drop_last=True
                            // 注意：javacpp-pytorch可能没有直接的DataLoader实现，这里使用简化的批量处理
                            println("\n--- DataLoader with drop_last=True ---")
                            val batchSize = 32L
                            val numBatches = dataset.length() / batchSize

                            for (i in 0 until numBatches) {
                                val startIdx = i * batchSize
                                val endIdx = startIdx + batchSize

                                var batchFeatures = dataset.getFeatures().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))
                                var batchLabels = dataset.getLabels().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))

                                println("Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes() + ", Labels shape=" + batchLabels.sizes())

                                // 关闭批次张量
                                batchFeatures.close()
                                batchLabels.close()
                            }

                            // 03: 多进程数据加载（javacpp-pytorch可能不支持，这里使用单进程模拟）
                            println("\nbegin num worker....")
                            println("build dataloader success....")

                            for (i in 0 until numBatches) {
                                val startIdx = i * batchSize
                                val endIdx = startIdx + batchSize

                                var batchFeatures = dataset2.getFeatures().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))
                                var batchLabels = dataset2.getLabels().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))

                                println("how fast loader...")
                                println("kk Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes() + ", Labels shape=" + batchLabels.sizes())

                                // 关闭批次张量
                                batchFeatures.close()
                                batchLabels.close()
                            }

                            // 04: GPU优化数据加载（如果有GPU可用）
                            println("\n--- GPU optimized loader ---")
                            for (i in 0 until 2) { // 只显示前2个批次
                                val startIdx = i * batchSize
                                val endIdx = startIdx + batchSize

                                var batchFeatures = dataset.getFeatures().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))
                                var batchLabels = dataset.getLabels().slice(0, LongOptional(startIdx), LongOptional(endIdx), LongOptional(1L))

                                println("read features " + batchFeatures.sizes())

                                // 如果有GPU可用，可以将张量移动到GPU
                                // if (torch.cuda.is_available()) {
                                //     batchFeatures = batchFeatures.to(torch.device(torch.CUDA));
                                //     batchLabels = batchLabels.to(torch.device(torch.CUDA));
                                // }

                                // 关闭批次张量
                                batchFeatures.close()
                                batchLabels.close()
                            }
                        }
                    }

                    // 05: 加权随机采样
                    println("\n--- Weighted Random Sampling ---")

                    // 为每个样本计算权重
                    val targetsList = listOf(900L, 100L)
                    var tt = torch.tensor(targetsList).to(ScalarType.Long).reshape(1)
                    println("tt shape: " + tt.sizes())

                    var class_counts = torch.bincount(tt)
                    val num_samples = targetsList.size

                    val sample_weightList = mutableListOf<Tensor>()
                    for (t in targetsList) {
                        val t1 = torch.div(torch.tensor(1.0), class_counts.index(t.toInt()))
                        sample_weightList.add(t1)
                    }

                    var sample_weights = torch.cat(sample_weightList.toTypedArray())

                    // 创建采样器（javacpp-pytorch可能没有直接的WeightedRandomSampler实现）
                    println("Sample weights: " + sample_weights)

                    // 关闭临时张量
                    tt.close()
                    class_counts.close()
                    sample_weights.close()
                    for (t in sample_weightList) {
                        t.close()
                    }
                }
            }
        } catch (e: Exception) {
            e.printStackTrace()
        }
    }
}
