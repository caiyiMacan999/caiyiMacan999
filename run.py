import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. 模拟“真实世界”的数据 (Ground Truth) -- [已修复量级]
# ==========================================
def generate_real_world_data(n_samples=1000):
    """
    生成模拟的实验数据。
    [关键修改]：现在使用接近真实玻璃纤维的量级 (E ~ 30000)，而不是橡皮筋 (E ~ 300)。
    """
    # 随机生成 拉伸应变 (strain) 和 剪切角度 (shear_angle)
    # strain: 0 ~ 0.2, angle: 0 ~ 60度 (转为弧度)
    strain = torch.rand(n_samples, 1) * 0.2
    shear_angle = torch.rand(n_samples, 1) * (np.pi / 3)
 
    # --- 基础项 ---
    # [关键修改 1] 把 300 改成 32200，和物理层对齐
    f_tensile = 32200.0 * strain 
    
    # [关键修改 2] 剪切力也稍微放大一点，假设材料比较硬
    f_shear = 100.0 * torch.sin(shear_angle)
    
    # --- 复杂项 (物理公式没覆盖到的“残差”) ---
    # [关键修改 3] 残差项也要相应放大，否则在几千的力面前，几十的残差就被忽略了
    # 假设有一个显著的“软化效应”（Softening），用负号表示力变小了
    f_softening = -5000.0 * torch.pow(strain, 2) 
    
    # 复杂的摩擦阻尼
    f_complex_friction = 50.0 * torch.pow(torch.sin(shear_angle), 2)
    
    # 真实总力 = 基础 + 剪切 + 软化(负) + 摩擦 + 噪音
    f_total_real = f_tensile + f_shear + f_softening + f_complex_friction
    f_total_real += 5.0 * torch.randn_like(f_total_real) # 噪音也放大一点

    return strain, shear_angle, f_total_real

# ==========================================
# 2. 定义物理基座 (Physics Base M_0)
# ==========================================
class HuangShearLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # ==========================================
        # 1. 定义论文里的物理参数 (参考 Table 1 & 2)
        # ==========================================
        # 临界剪切角 beta (论文里提到约 30度 ~ 50度开始挤压)
        self.beta = 40.0 * (np.pi / 180.0) 
        
        # 几何参数 (简化版，把论文公式里的一堆常数合并)
        # 比如 n^2 * M_f / L_frame 这种系数
        self.coeff_friction = 15.0   # 控制摩擦力的大小
        self.coeff_compression = 80.0 # 控制挤压力的硬度

    def forward(self, strain, shear_angle):
        # ==========================================
        # 1. 真实的拉伸部分 (Tensile) - Huang Eq. (25)
        # ==========================================
        # 论文参数参考：
        E_fiber = 32200.0  # 玻璃纤维本身的模量 (MPa) [cite: 2266]
        K = 400.0          # 控制变硬的快慢 [cite: 2273]
        epsilon_b = 0.008  # 临界应变（把波浪拉直需要的应变）[cite: 2273]
        Area = 1.1395      # 纱线截面积 [cite: 2254]

        # 修正后的模量 (随着应变增加，模量变大)
        # 公式 (25): E_corrected = E / (1 + exp(-K * (strain - eps_b)))
        # 注意：这里我们直接用修正模量计算当前的应力近似值
        denominator = 1.0 + torch.exp(-K * (strain - epsilon_b))
        E_corrected = E_fiber / denominator
        
        # 拉伸力 = 修正模量 * 面积 * 应变
        f_tensile = E_corrected * Area * strain

        # ==========================================
        # 2. 真实的剪切部分 (Shear) - Huang Eq. (33)
        # ==========================================
        denom_friction = torch.sin(np.pi/4 - shear_angle/2) + 1e-6
        f_friction = self.coeff_friction / denom_friction
        
        compression_active = torch.relu(shear_angle - self.beta)
        f_compression = self.coeff_compression * compression_active * torch.tan(shear_angle)
        
        f_shear = f_friction + f_compression

        return f_tensile + f_shear

# ==========================================
# 3. 定义神经网络适配器 (Neural Adaptor ΔM)
# ==========================================
class NeuralAdaptor(nn.Module):
    def __init__(self):
        super().__init__()
        # 一个3层MLP
        self.net = nn.Sequential(
            nn.Linear(2, 32), # 输入是 [strain, angle]
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1)  # 输出是力的修正值 (Residual)
        )
        
        # 关键技巧：把最后一层的权重初始化为 0
        # 这样训练开始前，修正值 ≈ 0，模型表现完全等于物理公式
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, strain, shear_angle):
        x = torch.cat([strain, shear_angle], dim=1)
        return self.net(x)

# ==========================================
# 4. 组装 NeuMA 混合模型
# ==========================================
class NeuMAModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.physics_base = HuangShearLayer() # 固定的物理知识
        self.neural_delta = NeuralAdaptor()      # 可学习的补丁

    def forward(self, strain, shear_angle):
        # 1. 物理计算 (Base)
        f_phys = self.physics_base(strain, shear_angle)
        
        # 2. 神经网络修正 (Residual)
        f_delta = self.neural_delta(strain, shear_angle)
        
        # 3. 最终预测 = 物理 + 补丁
        return f_phys + f_delta

def plot_results(model, strain, angle, real_force):
    """
    画图函数：生成汇报用的对比图
    """
    model.eval()
    with torch.no_grad():
        # 计算预测值
        phys_pred = model.physics_base(strain, angle).cpu().numpy()
        neuma_pred = model(strain, angle).cpu().numpy()
        
        # 转成 numpy 方便画图
        x_axis = strain.cpu().numpy().flatten()
        real_y = real_force.cpu().numpy().flatten()
        phys_y = phys_pred.flatten()
        neuma_y = neuma_pred.flatten()

    plt.figure(figsize=(10, 6))
    
    # 1. 画真实数据 (黑色散点)
    plt.scatter(x_axis, real_y, s=15, c='black', label='Ground Truth (Real Data)', alpha=0.6)
    
    # 2. 画纯物理预测 (红色虚线) - 应该是偏高的
    # 为了画线，我们需要把 x 轴排序，不然线是乱的
    sort_idx = np.argsort(x_axis)
    plt.plot(x_axis[sort_idx], phys_y[sort_idx], 'r--', linewidth=2, label='Physics Only (Huang et al.)')
    
    # 3. 画 NeuMA 预测 (蓝色点/线) - 应该完美覆盖黑色
    plt.scatter(x_axis, neuma_y, s=15, c='blue', marker='x', label='NeuMA Prediction', alpha=0.6)
    
    plt.xlabel("Strain (mm/mm)", fontsize=12)
    plt.ylabel("Force (N)", fontsize=12)
    plt.title("NeuMA Performance: Correcting Physics Model Error", fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # 保存图片
    plt.savefig("final_result.png", dpi=300)
    print("\n📊 图片已保存为 'final_result.png'！")
    plt.show()

# ==========================================
# 5. 训练主程序
# ==========================================
def main():
    # 1. 准备数据
    train_strain, train_angle, train_y = generate_real_world_data(1000)
    test_strain, test_angle, test_y = generate_real_world_data(200)

    # 2. 初始化模型
    model = NeuMAModel()
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    print("🚀 开始训练 NeuMA 模型...")
    print(f"{'Epoch':<10} | {'Loss':<10} | {'Physics Pred (Avg)':<20} | {'Neural Fix (Avg)':<20}")
    print("-" * 70)

    # 3. 训练循环
    for epoch in range(501):
        model.train()
        
        # 前向传播
        pred_y = model(train_strain, train_angle)
        loss = loss_fn(pred_y, train_y)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 打印日志
        if epoch % 50 == 0:
            # 观察一下：物理层贡献了多少？神经网络修补了多少？
            with torch.no_grad():
                phys_val = model.physics_base(train_strain, train_angle).mean().item()
                fix_val = model.neural_delta(train_strain, train_angle).mean().item()
            print(f"{epoch:<10} | {loss.item():.4f}     | {phys_val:.4f}               | {fix_val:.4f}")

    # 4. 测试与验证
    model.eval()
    with torch.no_grad():
        # 纯物理模型的预测 (没有 AI)
        pred_physics_only = model.physics_base(test_strain, test_angle)
        loss_physics = loss_fn(pred_physics_only, test_y).item()
        
        # NeuMA 模型的预测 (物理 + AI)
        pred_neuma = model(test_strain, test_angle)
        loss_neuma = loss_fn(pred_neuma, test_y).item()

    print("\n✅ 训练结束！最终对比：")
    print(f"1. 仅使用物理公式的误差 (MSE): {loss_physics:.4f} (这就是 Gap!)")
    print(f"2. 使用 NeuMA 混合模型的误差 (MSE): {loss_neuma:.4f} (Gap 被填补了!)")
    print(f"🚀 性能提升: {(loss_physics - loss_neuma)/loss_physics * 100:.2f}%")
    
    plot_results(model, test_strain, test_angle, test_y)

if __name__ == "__main__":
    main()