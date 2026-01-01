import org.bytedeco.pytorch.*;

import java.util.Random;

import static org.bytedeco.pytorch.global.torch.*;

public class Lesson05 {

    // SimpleCustomDataset 自定义数据集实现
    static class SimpleCustomDataset implements AutoCloseable {
        private final Tensor features;
        private final Tensor targets;
        private final long length;

        public SimpleCustomDataset(double[][] featureData, int[] labelData) {
            // 确保特征和标签的长度相同
            if (featureData.length != labelData.length) {
                throw new IllegalArgumentException("特征和标签的长度必须相同。");
            }

            this.length = featureData.length;
            
            // 将Java数组转换为PyTorch张量
            features = createFeatureTensor(featureData);
            targets = createLabelTensor(labelData);
        }

        // 创建特征张量
        private Tensor createFeatureTensor(double[][] featureData) {
            int numSamples = featureData.length;
            int numFeatures = featureData[0].length;
            
            // 将二维数组转换为一维数组
            double[] flatData = new double[numSamples * numFeatures];
            for (int i = 0; i < numSamples; i++) {
                System.arraycopy(featureData[i], 0, flatData, i * numFeatures, numFeatures);
            }
            
            // 创建张量
            return tensor(flatData, new LongArrayRef(numSamples, numFeatures)).to(ScalarType.Float);
        }

        // 创建标签张量
        private Tensor createLabelTensor(int[] labelData) {
            long[] longLabels = new long[labelData.length];
            for (int i = 0; i < labelData.length; i++) {
                longLabels[i] = labelData[i];
            }
            return tensor(longLabels, new LongArrayRef(labelData.length)).to(ScalarType.Long);
        }

        // 获取数据集大小
        public long length() {
            return length;
        }

        // 获取指定索引的样本
        public Example getItem(int idx) {
            if (idx < 0 || idx >= length) {
                throw new IndexOutOfBoundsException("索引超出范围: " + idx);
            }
            
            // 提取单个特征和标签
            Tensor feature = features.index(new LongArrayRef(idx));
            Tensor target = targets.index(new LongArrayRef(idx));
            
            return new Example(feature, target);
        }

        // 实现AutoCloseable接口，释放资源
        @Override
        public void close() {
            features.close();
            targets.close();
        }
    }

    // 简单的数据加载器辅助类
    static class SimpleDataLoader implements AutoCloseable {
        private final SimpleCustomDataset dataset;
        private final int batchSize;
        private final Random random;

        public SimpleDataLoader(SimpleCustomDataset dataset, int batchSize, boolean shuffle) {
            this.dataset = dataset;
            this.batchSize = batchSize;
            this.random = shuffle ? new Random() : null;
        }

        // 获取批次迭代器
        public BatchIterator iterator() {
            return new BatchIterator();
        }

        // 批次迭代器类
        class BatchIterator {
            private int currentIndex = 0;
            private final int[] indices;

            BatchIterator() {
                // 创建索引数组
                indices = new int[(int) dataset.length()];
                for (int i = 0; i < indices.length; i++) {
                    indices[i] = i;
                }

                // 如果需要随机打乱
                if (random != null) {
                    shuffleIndices();
                }
            }

            // 打乱索引
            private void shuffleIndices() {
                for (int i = indices.length - 1; i > 0; i--) {
                    int j = random.nextInt(i + 1);
                    int temp = indices[i];
                    indices[i] = indices[j];
                    indices[j] = temp;
                }
            }

            // 是否还有下一个批次
            public boolean hasNext() {
                return currentIndex < dataset.length();
            }

            // 获取下一个批次
            public Example next() {
                if (!hasNext()) {
                    throw new IllegalStateException("没有更多批次");
                }

                // 计算当前批次的大小
                int currentBatchSize = Math.min(batchSize, (int) dataset.length() - currentIndex);
                
                // 创建批次特征和标签
                Tensor batchFeatures = null;
                Tensor batchLabels = null;

                try {
                    // 获取第一个样本以确定形状
                    Example firstExample = dataset.getItem(indices[currentIndex]);
                    long[] featureShape = new long[firstExample.data().dimensions()];
                    for (int i = 0; i < featureShape.length; i++) {
                        featureShape[i] = firstExample.data().size(i);
                    }

                    // 创建批次特征张量（增加批次维度）
                    long[] batchFeatureShape = new long[featureShape.length + 1];
                    batchFeatureShape[0] = currentBatchSize;
                    System.arraycopy(featureShape, 0, batchFeatureShape, 1, featureShape.length);
                    batchFeatures = zeros(new LongArrayRef(batchFeatureShape)).to(ScalarType.Float);

                    // 创建批次标签张量
                    batchLabels = zeros(new LongArrayRef(currentBatchSize)).to(ScalarType.Long);

                    // 填充批次
                    for (int i = 0; i < currentBatchSize; i++) {
                        Example example = dataset.getItem(indices[currentIndex + i]);
                        Tensor feature = example.data();
                        Tensor label = example.target();

                        // 将特征复制到批次中
                        Tensor batchSlice = batchFeatures.slice(0, new LongOptional(i), new LongOptional(i + 1), new LongOptional(1));
                        batchSlice.copy_(feature);
                        batchSlice.close();

                        // 将标签复制到批次中
                        batchLabels.slice(0, new LongOptional(i), new LongOptional(i + 1), new LongOptional(1)).copy_(label);

                        feature.close();
                        label.close();
                    }

                    currentIndex += currentBatchSize;
                } catch (Exception e) {
                    if (batchFeatures != null) batchFeatures.close();
                    if (batchLabels != null) batchLabels.close();
                    throw e;
                }

                return new Example(batchFeatures, batchLabels);
            }
        }

        // 实现AutoCloseable接口
        @Override
        public void close() {
            // 数据集由外部管理，这里不关闭
        }
    }

    public static void main(String[] args) throws Exception {
        /* try to use MKL when available */
        System.setProperty("org.bytedeco.openblas.load", "mkl");

        // 01 - 示例用法
        System.out.println("=== 01 - 自定义数据集示例 ===");
        
        // 样本数据（随机生成）
        int numSamples = 100;
        int numFeatures = 10;
        
        // 生成特征数据
        double[][] featuresData = generateRandomFeatures(numSamples, numFeatures);
        // 生成标签数据（0-4的随机整数）
        int[] labelsData = generateRandomLabels(numSamples, 5);

        // 创建自定义数据集实例
        try (SimpleCustomDataset myDataset = new SimpleCustomDataset(featuresData, labelsData)) {

            // 访问数据集属性和元素
            System.out.println("数据集大小: " + myDataset.length());

            // 获取第一个样本
            Example firstSample = myDataset.getItem(0);
            Tensor featureSample = firstSample.data();
            Tensor labelSample = firstSample.target();
            System.out.println("\n第一个样本特征:");
            System.out.println(featureSample);
            System.out.println("第一个样本形状: " + shapeToString(featureSample.sizes()));
            System.out.println("第一个样本标签: " + labelSample);

            // 获取第十个样本
            Example tenthSample = myDataset.getItem(9);
            Tensor tenthFeatureSample = tenthSample.data();
            Tensor tenthLabelSample = tenthSample.target();
            System.out.println("\n第十个样本特征:");
            System.out.println(tenthFeatureSample);
            System.out.println("第十个样本形状: " + shapeToString(tenthFeatureSample.sizes()));
            System.out.println("第十个样本标签: " + tenthLabelSample);

            // 清理资源
            firstSample.close();
            featureSample.close();
            labelSample.close();
            tenthSample.close();
            tenthFeatureSample.close();
            tenthLabelSample.close();

            // 使用简单的数据加载器
            System.out.println("\n=== 使用简单的数据加载器 ===");
            try (SimpleDataLoader dataLoader = new SimpleDataLoader(myDataset, 16, true)) {
                SimpleDataLoader.BatchIterator iterator = dataLoader.iterator();
                
                int batchIndex = 0;
                while (iterator.hasNext()) {
                    Example batch = iterator.next();
                    Tensor batchFeatures = batch.data();
                    Tensor batchLabels = batch.target();
                    
                    System.out.println("\n批次 " + batchIndex + ":");
                    System.out.println("特征形状: " + shapeToString(batchFeatures.sizes()));
                    System.out.println("标签形状: " + shapeToString(batchLabels.sizes()));
                    
                    batchIndex++;
                    
                    // 清理资源
                    batch.close();
                    batchFeatures.close();
                    batchLabels.close();
                }
            }
        }
    }

    // 生成随机特征数据
    private static double[][] generateRandomFeatures(int numSamples, int numFeatures) {
        double[][] features = new double[numSamples][numFeatures];
        Random random = new Random();
        
        for (int i = 0; i < numSamples; i++) {
            for (int j = 0; j < numFeatures; j++) {
                features[i][j] = random.nextGaussian(); // 正态分布随机数
            }
        }
        
        return features;
    }

    // 生成随机标签数据
    private static int[] generateRandomLabels(int numSamples, int numClasses) {
        int[] labels = new int[numSamples];
        Random random = new Random();
        
        for (int i = 0; i < numSamples; i++) {
            labels[i] = random.nextInt(numClasses);
        }
        
        return labels;
    }

    // 辅助方法：将张量大小转换为字符串
    private static String shapeToString(LongArrayRef sizes) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < sizes.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(sizes.get(i));
        }
        sb.append("]");
        return sb.toString();
    }
}
