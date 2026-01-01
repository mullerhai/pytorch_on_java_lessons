//package lesson;
//
//import org.bytedeco.javacpp.PointerScope;
//import org.bytedeco.pytorch.*;
//import org.bytedeco.pytorch.global.torch;
//
//import java.util.ArrayList;
//import java.util.List;
//import java.util.stream.Collectors;
//
//// DummyDataset类实现
//class DummyDataset implements AutoCloseable {
//    private final Tensor features;
//    private final Tensor labels;
//    private final long num_samples;
//
//    public DummyDataset(long num_samples) {
//        this.num_samples = num_samples;
//        this.features = torch.randn(num_samples, 10);
//        this.labels = torch.randint(0, 2, new long[]{num_samples}).to(torch.ScalarType.Float);
//    }
//
//    public long length() {
//        return num_samples;
//    }
//
//    public Tensor getFeatures() {
//        return features;
//    }
//
//    public Tensor getLabels() {
//        return labels;
//    }
//
//    public PairTensorTensor getItem(long idx) {
//        return new PairTensorTensor(features.index(idx), labels.index(idx));
//    }
//
//    @Override
//    public void close() {
//        features.close();
//        labels.close();
//    }
//}
//
//// VariableSequenceDataset类实现
//class VariableSequenceDataset implements AutoCloseable {
//    private final List<Tensor> data;
//
//    public VariableSequenceDataset(Tensor... tensors) {
//        this.data = new ArrayList<>();
//        for (Tensor tensor : tensors) {
//            this.data.add(tensor);
//        }
//    }
//
//    public long length() {
//        return data.size();
//    }
//
//    public PairTensorTensor getItem(long idx) {
//        Tensor sequence = data.get((int) idx);
//        long label = sequence.size(0);
//        return new PairTensorTensor(sequence, torch.tensor(label).to( torch.ScalarType.Long));
//    }
//
//    @Override
//    public void close() {
//        for (Tensor tensor : data) {
//            tensor.close();
//        }
//    }
//}
//
//// SyntheticDataset类实现
//class SyntheticDataset implements AutoCloseable {
//    private final Tensor features;
//    private final Tensor labels;
//
//    public SyntheticDataset(Tensor features, Tensor labels) {
//        // 基本检查，确保特征和标签具有相同的样本数量
//        if (features.size(0) != labels.size(0)) {
//            throw new IllegalArgumentException("特征和标签的样本数量必须一致");
//        }
//        this.features = features;
//        this.labels = labels;
//    }
//
//    public long length() {
//        return features.size(0);
//    }
//
//    public PairTensorTensor getItem(long idx) {
//        return new PairTensorTensor(features.index(idx), labels.index(idx));
//    }
//
//    @Override
//    public void close() {
//        features.close();
//        labels.close();
//    }
//}
//
//// 辅助类：用于存储特征和标签对
//class PairTensorTensor implements AutoCloseable {
//    private final Tensor feature;
//    private final Tensor label;
//
//    public PairTensorTensor(Tensor feature, Tensor label) {
//        this.feature = feature;
//        this.label = label;
//    }
//
//    public Tensor getFeature() {
//        return feature;
//    }
//
//    public Tensor getLabel() {
//        return label;
//    }
//
//    @Override
//    public void close() {
//        feature.close();
//        label.close();
//    }
//}
//
//// 自定义collate函数的Java实现（由于javacpp-pytorch的限制，可能需要在DataLoader中使用不同的方式）
//class CollateFunctions {
//    public static PairTensorTensor padCollate(List<PairTensorTensor> batch) {
//        // 分离序列和标签
//        List<Tensor> sequences = batch.stream()
//                .map(PairTensorTensor::getFeature)
//                .collect(Collectors.toList());
//        List<Tensor> labels = batch.stream()
//                .map(PairTensorTensor::getLabel)
//                .collect(Collectors.toList());
//
//        // 将序列填充到批次中最长序列的长度
//        // 注意：javacpp-pytorch可能没有直接的pad_sequence方法，这里使用简化实现
//        // 实际应用中可能需要手动实现padding
//        Tensor padded_sequences = torch.cat(sequences.toArray(new Tensor[0]));
//
//        // 堆叠标签
//        Tensor labels_tensor = torch.cat(labels.toArray(new Tensor[0]));
//
//        return new PairTensorTensor(padded_sequences, labels_tensor);
//    }
//}
//
//public class Lesson05_2 {
//    public static void main(String[] args) {
//        try (PointerScope scope = new PointerScope()) {
//            // 示例1：bincount使用
//            Tensor input = torch.randint(0, 8, new long[]{5}, torch.torch_int64());
//            Tensor weights = torch.linspace(0, 1, 5);
//            Tensor inBin = torch.bincount(input, weights);
//            System.out.println("bincount result:");
//            System.out.println(inBin);
//
//            // 关闭临时张量
//            input.close();
//            weights.close();
//            inBin.close();
//
//            // 01: 实例化数据集和DataLoader
//            try (DummyDataset dataset = new DummyDataset(105);
//                 DummyDataset dataset2 = new DummyDataset(105)) {
//
//                System.out.println("\nDataset size: " + dataset.length());
//
//                // 02: DataLoader with drop_last=True
//                // 注意：javacpp-pytorch可能没有直接的DataLoader实现，这里使用简化的批量处理
//                System.out.println("\n--- DataLoader with drop_last=True ---");
//                long batchSize = 32;
//                long numBatches = dataset.length() / batchSize;
//
//                for (long i = 0; i < numBatches; i++) {
//                    long startIdx = i * batchSize;
//                    long endIdx = startIdx + batchSize;
//                    
//                    Tensor batchFeatures = dataset.getFeatures().slice(0, startIdx, endIdx);
//                    Tensor batchLabels = dataset.getLabels().slice(0, startIdx, endIdx);
//                    
//                    System.out.println("Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes() + ", Labels shape=" + batchLabels.sizes());
//                    
//                    // 关闭批次张量
//                    batchFeatures.close();
//                    batchLabels.close();
//                }
//
//                // 03: 多进程数据加载（javacpp-pytorch可能不支持，这里使用单进程模拟）
//                System.out.println("\nbegin num worker....");
//                System.out.println("build dataloader success....");
//                
//                for (long i = 0; i < numBatches; i++) {
//                    long startIdx = i * batchSize;
//                    long endIdx = startIdx + batchSize;
//                    
//                    Tensor batchFeatures = dataset2.getFeatures().slice(0, startIdx, endIdx);
//                    Tensor batchLabels = dataset2.getLabels().slice(0, startIdx, endIdx);
//                    
//                    System.out.println("how fast loader...");
//                    System.out.println("kk Batch " + (i + 1) + ": Features shape=" + batchFeatures.sizes() + ", Labels shape=" + batchLabels.sizes());
//                    
//                    // 关闭批次张量
//                    batchFeatures.close();
//                    batchLabels.close();
//                }
//
//                // 04: GPU优化数据加载（如果有GPU可用）
//                System.out.println("\n--- GPU optimized loader ---");
//                for (long i = 0; i < 2; i++) { // 只显示前2个批次
//                    long startIdx = i * batchSize;
//                    long endIdx = startIdx + batchSize;
//                    
//                    Tensor batchFeatures = dataset.getFeatures().slice(0, startIdx, endIdx);
//                    Tensor batchLabels = dataset.getLabels().slice(0, startIdx, endIdx);
//                    
//                    System.out.println("read features " + batchFeatures.sizes());
//                    
//                    // 如果有GPU可用，可以将张量移动到GPU
//                    // if (torch.cuda.is_available()) {
//                    //     batchFeatures = batchFeatures.to(torch.device(torch.CUDA));
//                    //     batchLabels = batchLabels.to(torch.device(torch.CUDA));
//                    // }
//                    
//                    // 关闭批次张量
//                    batchFeatures.close();
//                    batchLabels.close();
//                }
//            }
//
//            // 05: 加权随机采样
//            System.out.println("\n--- Weighted Random Sampling ---");
//            
//            // 为每个样本计算权重
//            List<Long> targetsList = List.of(900L, 100L);
//            Tensor tt = torch.tensor(targetsList).to(torch.ScalarType.Long).reshape(1);
//            System.out.println("tt shape: " + tt.sizes());
//            
//            Tensor class_counts = torch.bincount(tt);
//            long num_samples = targetsList.size();
//            
//            List<Tensor> sample_weightList = new ArrayList<>();
//            for (Long t : targetsList) {
//                Tensor t1 = torch.div(torch.tensor(1.0), class_counts.index(t.intValue()));
//                sample_weightList.add(t1);
//            }
//            
//            Tensor sample_weights = torch.cat(sample_weightList.toArray(new Tensor[0]));
//            
//            // 创建采样器（javacpp-pytorch可能没有直接的WeightedRandomSampler实现）
//            System.out.println("Sample weights: " + sample_weights);
//            
//            // 关闭临时张量
//            tt.close();
//            class_counts.close();
//            sample_weights.close();
//            for (Tensor t : sample_weightList) {
//                t.close();
//            }
//
//        } catch (Exception e) {
//            e.printStackTrace();
//        }
//    }
//}
