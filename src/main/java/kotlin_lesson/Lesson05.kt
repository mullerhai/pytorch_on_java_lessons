import org.bytedeco.javacpp.*
import org.bytedeco.pytorch.*
import org.bytedeco.pytorch.global.torch.*
import java.util.Random

object Lesson05 {

    // SimpleCustomDataset 自定义数据集实现
    class SimpleCustomDataset(private val featureData: Array<DoubleArray>, private val labelData: IntArray) : AutoCloseable {
        private val features: Tensor
        private val targets: Tensor
        private val length: Long

        init {
            // 确保特征和标签的长度相同
            if (featureData.size != labelData.size) {
                throw IllegalArgumentException("特征和标签的长度必须相同。")
            }

            this.length = featureData.size.toLong()
            
            // 将Java数组转换为PyTorch张量
            features = createFeatureTensor(featureData)
            targets = createLabelTensor(labelData)
        }

        // 创建特征张量
        private fun createFeatureTensor(featureData: Array<DoubleArray>): Tensor {
            val numSamples = featureData.size
            val numFeatures = featureData[0].size
            
            // 将二维数组转换为一维数组
            val flatData = DoubleArray(numSamples * numFeatures)
            for (i in featureData.indices) {
                System.arraycopy(featureData[i], 0, flatData, i * numFeatures, numFeatures)
            }
            
            // 创建张量
            return tensor(flatData, LongArrayRef(numSamples.toLong(), numFeatures.toLong())).to(ScalarType.Float)
        }

        // 创建标签张量
        private fun createLabelTensor(labelData: IntArray): Tensor {
            val longLabels = LongArray(labelData.size) { i -> labelData[i].toLong() }
            return tensor(longLabels, LongArrayRef(labelData.size.toLong())).to(ScalarType.Long)
        }

        // 获取数据集大小
        fun length(): Long {
            return length
        }

        // 获取指定索引的样本
        fun getItem(idx: Int): Example {
            if (idx < 0 || idx >= length) {
                throw IndexOutOfBoundsException("索引超出范围: $idx")
            }
            
            // 提取单个特征和标签
            val feature = features.index(LongArrayRef(idx.toLong()))
            val target = targets.index(LongArrayRef(idx.toLong()))
            
            return Example(feature, target)
        }

        // 实现AutoCloseable接口，释放资源
        override fun close() {
            features.close()
            targets.close()
        }
    }

    // 简单的数据加载器辅助类
    class SimpleDataLoader(private val dataset: SimpleCustomDataset, private val batchSize: Int, private val shuffle: Boolean) : AutoCloseable {
        private val random: Random? = if (shuffle) Random() else null

        // 获取批次迭代器
        fun iterator(): BatchIterator {
            return BatchIterator()
        }

        // 批次迭代器类
        inner class BatchIterator {
            private var currentIndex: Int = 0
            private val indices: IntArray

            init {
                // 创建索引数组
                indices = IntArray(dataset.length().toInt()) { it }

                // 如果需要随机打乱
                if (random != null) {
                    shuffleIndices()
                }
            }

            // 打乱索引
            private fun shuffleIndices() {
                for (i in indices.indices.reversed()) {
                    val j = random!!.nextInt(i + 1)
                    val temp = indices[i]
                    indices[i] = indices[j]
                    indices[j] = temp
                }
            }

            // 是否还有下一个批次
            fun hasNext(): Boolean {
                return currentIndex < dataset.length()
            }

            // 获取下一个批次
            fun next(): Example {
                if (!hasNext()) {
                    throw IllegalStateException("没有更多批次")
                }

                // 计算当前批次的大小
                val currentBatchSize = Math.min(batchSize, dataset.length().toInt() - currentIndex)
                
                // 创建批次特征和标签
                var batchFeatures: Tensor? = null
                var batchLabels: Tensor? = null

                try {
                    // 获取第一个样本以确定形状
                    val firstExample = dataset.getItem(indices[currentIndex])
                    val featureShape = LongArray(firstExample.data().dimensions()) { i -> firstExample.data().size(i) }

                    // 创建批次特征张量（增加批次维度）
                    val batchFeatureShape = LongArray(featureShape.size + 1)
                    batchFeatureShape[0] = currentBatchSize.toLong()
                    System.arraycopy(featureShape, 0, batchFeatureShape, 1, featureShape.size)
                    batchFeatures = zeros(LongArrayRef(batchFeatureShape)).to(ScalarType.Float)

                    // 创建批次标签张量
                    batchLabels = zeros(LongArrayRef(currentBatchSize.toLong())).to(ScalarType.Long)

                    // 填充批次
                    for (i in 0 until currentBatchSize) {
                        val example = dataset.getItem(indices[currentIndex + i])
                        val feature = example.data()
                        val label = example.target()

                        // 将特征复制到批次中
                        val batchSlice = batchFeatures.slice(0, LongOptional(i.toLong()), LongOptional(i + 1L), LongOptional(1L))
                        batchSlice.copy_(feature)
                        batchSlice.close()

                        // 将标签复制到批次中
                        batchLabels.slice(0, LongOptional(i.toLong()), LongOptional(i + 1L), LongOptional(1L)).copy_(label)

                        feature.close()
                        label.close()
                    }

                    currentIndex += currentBatchSize
                } catch (e: Exception) {
                    batchFeatures?.close()
                    batchLabels?.close()
                    throw e
                }

                return Example(batchFeatures!!, batchLabels!!)
            }
        }

        // 实现AutoCloseable接口
        override fun close() {
            // 数据集由外部管理，这里不关闭
        }
    }

    @JvmStatic
    fun main(args: Array<String>) {
        /* try to use MKL when available */
        System.setProperty("org.bytedeco.openblas.load", "mkl")

        // 01 - 示例用法
        println("=== 01 - 自定义数据集示例 ===")
        
        // 样本数据（随机生成）
        val numSamples = 100
        val numFeatures = 10
        
        // 生成特征数据
        val featuresData = generateRandomFeatures(numSamples, numFeatures)
        // 生成标签数据（0-4的随机整数）
        val labelsData = generateRandomLabels(numSamples, 5)

        // 创建自定义数据集实例
        SimpleCustomDataset(featuresData, labelsData).use { myDataset ->
            // 访问数据集属性和元素
            println("数据集大小: " + myDataset.length())

            // 获取第一个样本
            var firstSample = myDataset.getItem(0)
            var featureSample = firstSample.data()
            var labelSample = firstSample.target()
            println("\n第一个样本特征:")
            println(featureSample)
            println("第一个样本形状: " + shapeToString(featureSample.sizes()))
            println("第一个样本标签: " + labelSample)

            // 获取第十个样本
            var tenthSample = myDataset.getItem(9)
            var tenthFeatureSample = tenthSample.data()
            var tenthLabelSample = tenthSample.target()
            println("\n第十个样本特征:")
            println(tenthFeatureSample)
            println("第十个样本形状: " + shapeToString(tenthFeatureSample.sizes()))
            println("第十个样本标签: " + tenthLabelSample)

            // 清理资源
            firstSample.close()
            featureSample.close()
            labelSample.close()
            tenthSample.close()
            tenthFeatureSample.close()
            tenthLabelSample.close()

            // 使用简单的数据加载器
            println("\n=== 使用简单的数据加载器 ===")
            SimpleDataLoader(myDataset, 16, true).use { dataLoader ->
                val iterator = dataLoader.iterator()
                
                var batchIndex = 0
                while (iterator.hasNext()) {
                    var batch = iterator.next()
                    var batchFeatures = batch.data()
                    var batchLabels = batch.target()
                    
                    println("\n批次 $batchIndex:")
                    println("特征形状: " + shapeToString(batchFeatures.sizes()))
                    println("标签形状: " + shapeToString(batchLabels.sizes()))
                    
                    batchIndex++
                    
                    // 清理资源
                    batch.close()
                    batchFeatures.close()
                    batchLabels.close()
                }
            }
        }
    }

    // 生成随机特征数据
    private fun generateRandomFeatures(numSamples: Int, numFeatures: Int): Array<DoubleArray> {
        val features = Array(numSamples) { DoubleArray(numFeatures) }
        val random = Random()
        
        for (i in features.indices) {
            for (j in features[i].indices) {
                features[i][j] = random.nextGaussian() // 正态分布随机数
            }
        }
        
        return features
    }

    // 生成随机标签数据
    private fun generateRandomLabels(numSamples: Int, numClasses: Int): IntArray {
        val labels = IntArray(numSamples)
        val random = Random()
        
        for (i in labels.indices) {
            labels[i] = random.nextInt(numClasses)
        }
        
        return labels
    }

    // 辅助方法：将张量大小转换为字符串
    private fun shapeToString(sizes: LongArrayRef): String {
        val sb = StringBuilder("[")
        for (i in 0 until sizes.size()) {
            if (i > 0) sb.append(", ")
            sb.append(sizes.get(i))
        }
        sb.append("]")
        return sb.toString()
    }
}
