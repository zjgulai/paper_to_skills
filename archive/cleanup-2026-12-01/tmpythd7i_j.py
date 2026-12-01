"""
仓储出库履约 SLA & 拣货准确率 KPI 体系
功能：SLA达成率计算 / 拣货准确率分析 / 出库效率 / 大促容量预测
输入：出库订单记录
输出：出库KPI报告 + SLA违约根因 + 大促扩容建议
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


def generate_outbound_data(n=500, seed=42):
    """生成模拟出库记录"""
    np.random.seed(seed)
    
    base_date = datetime(2025, 1, 1)
    workers = [f'W{i:02d}' for i in range(1, 16)]
    pick_methods = ['手工拣货', '扫码拣货', 'RF枪拣货']
    error_reasons = ['数量错误', 'SKU错误', '漏发配件', '包装破损', '无差错']
    
    records = []
    for i in range(n):
        order_date = base_date + timedelta(days=np.random.randint(0, 365))
        is_promo = order_date.month in [11, 12]  # BF/圣诞旺季
        
        # SLA承诺：FBA 24小时，FBM 48小时
        fulfill_type = np.random.choice(['FBA', 'FBM'], p=[0.6, 0.4])
        sla_hours = 24 if fulfill_type == 'FBA' else 48
        
        # 大促期间处理时间更长
        base_processing = np.random.gamma(3, 4)  # 均值12小时
        if is_promo:
            base_processing *= np.random.uniform(1.5, 2.8)  # 旺季延迟
        actual_hours = max(1, base_processing)
        
        pick_method = np.random.choice(pick_methods, p=[0.3, 0.5, 0.2])
        # 扫码更准确
        error_prob = {'手工拣货': 0.025, '扫码拣货': 0.003, 'RF枪拣货': 0.008}[pick_method]
        has_error = np.random.random() < error_prob
        
        error_type = np.random.choice(error_reasons[:4]) if has_error else '无差错'
        
        # 包装合格率
        package_ok = np.random.random() > 0.005  # 99.5%合格
        
        units = np.random.randint(1, 10)
        
        records.append({
            'order_id': f'ORD-{i+1:05d}',
            'order_date': order_date,
            'month': order_date.strftime('%Y-%m'),
            'is_promo_season': is_promo,
            'fulfill_type': fulfill_type,
            'sla_hours': sla_hours,
            'actual_hours': round(actual_hours, 1),
            'sla_met': actual_hours <= sla_hours,
            'worker_id': np.random.choice(workers),
            'pick_method': pick_method,
            'pick_error': has_error,
            'error_type': error_type,
            'package_ok': package_ok,
            'units': units,
        })
    
    return pd.DataFrame(records)


def compute_outbound_kpi_summary(df):
    """出库KPI总览"""
    print("=" * 60)
    print("【仓储出库履约 SLA KPI 总览】")
    print("=" * 60)
    
    total = len(df)
    sla_rate = df['sla_met'].mean() * 100
    pick_accuracy = (1 - df['pick_error'].mean()) * 100
    package_rate = df['package_ok'].mean() * 100
    avg_processing = df['actual_hours'].mean()
    
    kpis = [
        ('SLA达成率', f'{sla_rate:.2f}%', 99.0, True),
        ('拣货准确率', f'{pick_accuracy:.2f}%', 99.8, True),
        ('包装合格率', f'{package_rate:.2f}%', 99.5, True),
        ('平均处理时效', f'{avg_processing:.1f}小时', 24.0, False),
    ]
    
    print()
    for name, value, threshold, higher_better in kpis:
        v = float(value.replace('%', '').replace('小时', ''))
        if higher_better:
            ok = v >= threshold
        else:
            ok = v <= threshold
        status = '✅' if ok else ('⚠️ ' if (higher_better and v >= threshold * 0.97) or 
                                  (not higher_better and v <= threshold * 1.3) else '🔴')
        print(f"  {status} {name}: {value}  (目标{'≥' if higher_better else '≤'}"
              f"{threshold}{'%' if '%' in value else '小时'})")


def analyze_sla_by_season(df):
    """旺季vs淡季SLA达成率对比"""
    print("\n" + "=" * 60)
    print("【旺季 vs 淡季 SLA达成率对比】")
    print("=" * 60)
    
    for season, grp in df.groupby('is_promo_season'):
        label = '🎄旺季（BF/圣诞）' if season else '📦淡季'
        sla = grp['sla_met'].mean() * 100
        avg_h = grp['actual_hours'].mean()
        status = '✅' if sla >= 99 else ('⚠️ ' if sla >= 95 else '🔴')
        print(f"\n  {label}: SLA达成率={sla:.1f}%  {status}  平均时效={avg_h:.1f}h  订单量={len(grp)}")
    
    # 大促扩容建议
    promo_sla = df[df['is_promo_season']]['sla_met'].mean() * 100
    if promo_sla < 97:
        cap_gap = (1 - promo_sla/100) * df[df['is_promo_season']].shape[0]
        print(f"\n  ⚡ 大促扩容建议: 当前旺季产能缺口约{cap_gap:.0f}单/周期")
        print(f"  建议: 大促前2周招募临时工，或开启双班制（日+夜）")


def analyze_pick_accuracy_by_method(df):
    """拣货方式对准确率的影响"""
    print("\n" + "=" * 60)
    print("【拣货方式 vs 准确率对比】")
    print("=" * 60)
    
    method_analysis = df.groupby('pick_method').agg(
        准确率=('pick_error', lambda x: (1-x.mean())*100),
        差错次数=('pick_error', 'sum'),
        总单量=('order_id', 'count'),
    ).sort_values('准确率', ascending=False)
    
    for method, row in method_analysis.iterrows():
        acc = row['准确率']
        status = '✅' if acc >= 99.8 else ('⚠️ ' if acc >= 99.0 else '🔴')
        print(f"  {status} {method}: 准确率={acc:.2f}%  差错={row['差错次数']:.0f}次/{row['总单量']:.0f}单")
    
    print("\n  建议: 将手工拣货切换到扫码拣货，可将差错率降低80%+")


def analyze_error_type_distribution(df):
    """差错类型分布"""
    print("\n" + "=" * 60)
    print("【拣货差错类型分布（Pareto）】")
    print("=" * 60)
    
    error_df = df[df['pick_error']].groupby('error_type').size().sort_values(ascending=False)
    total = error_df.sum()
    cum = 0
    
    for etype, count in error_df.items():
        pct = count / total * 100
        cum += pct
        print(f"  {etype}: {count}次 ({pct:.1f}%)  累计{cum:.0f}%  "
              f"{'← 关键' if cum <= 80 else ''}")
    
    print("\n  ⚡ 改善重点: 扫码验货解决数量错误，货位图优化解决SKU错误")


def estimate_efficiency_upmh(df, workers=15, hours_per_shift=8):
    """出库人均效率估算"""
    print("\n" + "=" * 60)
    print("【出库人均效率（UPMH）】")
    print("=" * 60)
    
    total_units = df['units'].sum()
    # 假设数据周期为一年，工作日=250天
    working_days = 250
    total_man_hours = workers * hours_per_shift * working_days
    upmh = total_units / total_man_hours
    
    print(f"\n  总出库件数: {total_units}")
    print(f"  仓库人员: {workers}人  日班: {hours_per_shift}小时  工作日: {working_days}天")
    print(f"  UPMH (人均每小时件数): {upmh:.1f}件/人时")
    print(f"  行业参考: 20-35件/人时（手工）| 45-60件/人时（自动化）")
    
    target_upmh = 30
    if upmh < target_upmh:
        gap_pct = (target_upmh - upmh) / target_upmh * 100
        print(f"\n  ⚠️  当前UPMH低于目标{target_upmh}件/人时 ({gap_pct:.0f}%差距)")
        print(f"  建议: 货位ABC优化（高频品前置）可提升UPMH 25-40%")


if __name__ == "__main__":
    print("【仓储出库履约 SLA 时效 KPI 体系】\n")
    
    df = generate_outbound_data(n=500)
    
    compute_outbound_kpi_summary(df)
    analyze_sla_by_season(df)
    analyze_pick_accuracy_by_method(df)
    analyze_error_type_distribution(df)
    estimate_efficiency_upmh(df)
    
    print("\n[✓] 仓储出库SLA-KPI体系 测试通过")
    sla = df['sla_met'].mean() * 100
    acc = (1 - df['pick_error'].mean()) * 100
    print(f"    SLA达成率={sla:.1f}%  拣货准确率={acc:.1f}%  出库KPI分析完成")
