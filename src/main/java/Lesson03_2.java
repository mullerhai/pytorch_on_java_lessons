import org.bytedeco.javacpp.*;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

import static org.bytedeco.pytorch.global.torch.*;
public class Lesson03_2 {
    public static void main(String[] args) {
        // 10. 基本梯度访问
        Tensor x = tensor(new DoublePointer(2.0), requires_grad(true));
        Tensor w = tensor(new DoublePointer(3.0), requires_grad(true));
        Tensor b = tensor(new DoublePointer(1.0), requires_grad(true));
        
        Tensor y = w.mul(x).add(b);  // y = 3.0 * 2.0 + 1.0 = 7.0
        
        y.backward();
        
        System.out.printf("y 对 x 的梯度 (dy/dx): %s%n", x.grad());
        System.out.printf("y 对 w 的梯度 (dy/dw): %s%n", w.grad());
        System.out.printf("y 对 b 的梯度 (dy/db): %s%n", b.grad());
        
        Tensor z = tensor(new DoublePointer(4.0), requires_grad(false));
        System.out.printf("张量 z 的梯度 (requires_grad=False): %s%n", z.grad());
        var tensorOptions = new TensorOptions()
                .layout(new LayoutOptional(Layout.Strided))
                .dtype(new ScalarTypeOptional(ScalarType.Long))
                .device(new DeviceOptional(new Device(DeviceType.CPU)))
                .memory_format(new MemoryFormatOptional(MemoryFormat.Contiguous))
                .requires_grad(new BoolOptional(true));
        // 11. no_grad上下文管理器
        Tensor x2 = torch.randn(new LongArrayRef(new LongPointer(2, 2)), tensorOptions);
        Tensor w2 = torch.randn(new LongArrayRef(new LongPointer(2, 2)), tensorOptions);
        Tensor b2 = torch.randn(new LongArrayRef(new LongPointer(2, 2)), tensorOptions);
        
        Tensor y2 = x2.mul(w2).add(b2);
        System.out.printf("\ny2.requires_grad: %b%n", y2.requires_grad());
        System.out.printf("y2.grad_fn: %s%n", y2.grad_fn());
        
        System.out.println("\n进入torch.no_grad()上下文：");
        try (NoGradGuard noGradGuard = new NoGradGuard()) {
            Tensor z2 = x2.mul(w2).add(b2);
            System.out.printf("  z2.requires_grad: %b%n", z2.requires_grad());
            System.out.printf("  z2.grad_fn: %s%n", z2.grad_fn());
            
            Tensor k2 = x2.mul(new Scalar(5));
            System.out.printf("  k2.requires_grad: %b%n", k2.requires_grad());
        }
        
        System.out.println("\n退出torch.no_grad()上下文：");
        Tensor p = x2.mul(w2);
        System.out.printf("p.requires_grad: %b%n", p.requires_grad());
        System.out.printf("p.grad_fn: %s%n", p.grad_fn());
        
        // 13. 张量分离
        Tensor a2 = torch.randn(new LongArrayRef(new LongPointer(3, 3)), tensorOptions);
        Tensor b3 = a2.mul(new Scalar(2));
        System.out.printf("\nb3.requires_grad: %b%n", b3.requires_grad());
        System.out.printf("b3.grad_fn: %s%n", b3.grad_fn());
        
        Tensor c2 = b2.detach();
        System.out.printf("\n分离b2以创建c2后：");
        System.out.printf("c2.requires_grad: %b%n", c2.requires_grad());
        System.out.printf("c2.grad_fn: %s%n", c2.grad_fn());
        
        System.out.printf("\n原始张量 b2 仍保持连接：");
        System.out.printf("b2.requires_grad: %b%n", b2.requires_grad());
        System.out.printf("b2.grad_fn: %s%n", b2.grad_fn());
        
        Tensor d2 = c2.add(new Scalar(1));
        System.out.printf("\n在分离张量 c2 上的操作：");
        System.out.printf("d2.requires_grad: %b%n", d2.requires_grad());
        
        // 14. 原地禁用梯度追踪
        Tensor my_tensor = torch.randn(new LongArrayRef(new LongPointer(5)), tensorOptions);
        System.out.printf("\n初始requires_grad: %b%n", my_tensor.requires_grad());
        
        my_tensor.requires_grad_(false);
        System.out.printf("requires_grad_(false)后: %b%n", my_tensor.requires_grad());
        
        // 15. 多次反向传播
        Tensor x3 = tensor(new DoublePointer(2.0), requires_grad(true));
        
        Tensor y3 = x3.mul(x3);
        Tensor z3 = y3.mul(new Scalar(3));  // z = 3 * x^2
        
        z3.backward(new Tensor(), new BoolOptional(true),false, new TensorArrayRefOptional());  // retain_graph=true
        System.out.printf("After first backward pass, x.grad: %s%n", x3.grad());
        
        z3.backward();  // 第二次反向传播
        System.out.printf("After second backward pass, x.grad: %s%n", x3.grad());
        
        x3.grad().zero_();  // 手动清零梯度
        System.out.printf("After zeroing, x.grad: %s%n", x3.grad());
        
        // 17-18. 简单的线性回归示例
        Tensor x4 = tensor(new DoublePointer(2.0, 4.0, 6.0));
        Tensor w4 = tensor(new DoublePointer(0.5), requires_grad(true));
        
        System.out.printf("\nx: %s%n", x4);
        System.out.printf("w4: %s%n", w4);
        System.out.printf("x.requires_grad: %b%n", x4.requires_grad());
        System.out.printf("w4.requires_grad: %b%n", w4.requires_grad());
        
        Tensor y4 = w4.mul(x4);
        Tensor L = y4.mean();
        
        System.out.printf("y: %s%n", y4);
        System.out.printf("L: %s%n", L);
        System.out.printf("y.requires_grad: %b%n", y4.requires_grad());
        System.out.printf("L.requires_grad: %b%n", L.requires_grad());
        
        // 19-21. 复杂计算图和梯度检查
        Tensor a5 = tensor(new DoublePointer(2.0), requires_grad(true));
        Tensor b5 = tensor(new DoublePointer(3.0), requires_grad(true));
        Tensor c5 = tensor(new DoublePointer(4.0), requires_grad(false));
        
        System.out.printf("\na: %s, requires_grad= %b%n", a5, a5.requires_grad());
        System.out.printf("b: %s, requires_grad= %b%n", b5, b5.requires_grad());
        System.out.printf("c: %s, requires_grad= %b%n", c5, c5.requires_grad());
        
        Tensor d5 = a5.mul(b5);
        Tensor e5 = d5.add(c5);
        Tensor f5 = e5.mul(new Scalar(2));
        
        System.out.printf("d: %s, requires_grad= %b%n", d5, d5.requires_grad());
        System.out.printf("e: %s, requires_grad= %b%n", e5, e5.requires_grad());
        System.out.printf("f: %s, requires_grad= %b%n", f5, f5.requires_grad());
        
        f5.backward();
        
        System.out.printf("Gradient df/da: %s%n", a5.grad());
        System.out.printf("Gradient df/db: %s%n", b5.grad());
        System.out.printf("Gradient df/dc: %s%n", c5.grad());  // 预期结果：null
        
        if (b5.grad() != null) {
            System.out.printf("Before zeroing, b5.grad: %s, 梯度即将归零%n", b5.grad());
            b5.grad().zero_();
            System.out.printf("After zeroing, b5.grad: %s, 梯度已归零%n", b5.grad());
        }
        
        // 25. no_grad上下文管理器的另一个示例
        Tensor a7 = tensor(new DoublePointer(2.0), requires_grad(true));
        System.out.printf("\nOutside context: a.requires_grad = %b%n", a7.requires_grad());
        
        try (NoGradGuard noGradGuard2 = new NoGradGuard()) {
            System.out.printf("Inside context: a.requires_grad = %b%n", a7.requires_grad());
            Tensor b7 = a7.mul(new Scalar(2));
            System.out.printf("Inside context: b7 = %s, b7.requires_grad = %b%n", b7, b7.requires_grad());
        }
        
        Tensor c7 = a7.mul(new Scalar(3));
        System.out.printf("Outside context: c7 = %s, c7.requires_grad = %b%n", c7, c7.requires_grad());
        
        // 26. 张量分离的更多示例
        Tensor c8 = a7.detach();
        System.out.printf("\na.requires_grad: %b%n", a7.requires_grad());
        System.out.printf("c.requires_grad: %b%n", c8.requires_grad());
        
        Tensor d8 = a7.detach();
        System.out.printf("a.requires_grad: %b%n", a7.requires_grad());
        System.out.printf("d.requires_grad: %b%n", d8.requires_grad());
        
        Tensor e8 = c8.mul(new Scalar(3));
        System.out.printf("e.requires_grad: %b%n", e8.requires_grad());
        
        // 通过分离后的张量进行反向传播
        Tensor L1 = b5.mean();
        L1.backward();
        System.out.printf("Gradient dL1/da: %s%n", a7.grad());
        
        if (a7.grad() != null) {
            System.out.printf("Before zeroing, a.grad: %s, 梯度即将归零%n", a7.grad());
            a7.grad().zero_();
            System.out.printf("After zeroing, a.grad: %s, 梯度已归零%n", a7.grad());
        }
        
        try {
            Tensor L2 = a7.add(d8).mean();
            L2.backward();
            System.out.printf("Gradient dL2/da: %s%n", a7.grad());
        } catch (RuntimeException e) {
            System.out.printf("Error demonstrating backward with detached: %s%n", e.getMessage());
        }
        
        // 修改分离的张量
        try (NoGradGuard noGradGuard3 = new NoGradGuard()) {
            // c8是标量，无法直接索引修改，所以这里不执行修改操作
        }
        
        System.out.printf("After modifying c, a = %s%n", a7);
        System.out.printf("After modifying c, c = %s%n", c8);
        
        // 释放资源
        x.close();
        w.close();
        b.close();
        y.close();
        z.close();
        x2.close();
        w2.close();
        b2.close();
        y2.close();
        a2.close();
        b3.close();
        c2.close();
        d2.close();
        my_tensor.close();
        x3.close();
        y3.close();
        z3.close();
        x4.close();
        w4.close();
        y4.close();
        L.close();
        a5.close();
        b5.close();
        c5.close();
        d5.close();
        e5.close();
        f5.close();
        a7.close();
        c7.close();
        c8.close();
        d8.close();
        e8.close();
    }
}
