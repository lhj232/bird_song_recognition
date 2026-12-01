<template>
  <div class="about-page">
    <h2 class="mb-card-title">关于系统</h2>

    <el-card shadow="never" class="mb-card">
      <template #header><b>MambaBird 鸟类声音识别系统</b></template>
      <p>
        本系统是 BirdCLEF2024（182 类鸟声）研究项目的一部分，提供上传音频的物种识别、多模型并列比较、
        模型档案与外部验证结果展示。
      </p>
      <el-descriptions :column="2" border size="small">
        <el-descriptions-item label="识别类别">182 类鸟种</el-descriptions-item>
        <el-descriptions-item label="系统滑窗">5 s 窗口 / 2.5 s 步长</el-descriptions-item>
        <el-descriptions-item label="默认模型">FA2-RandomCrop B42</el-descriptions-item>
        <el-descriptions-item label="模型数量">5 条路线（3 Mamba + Perch-MLP + Fusion）</el-descriptions-item>
      </el-descriptions>
    </el-card>

    <el-card shadow="never" class="mb-card">
      <template #header><b>指标口径（重要）</b></template>
      <ul class="list">
        <li><b>BirdCLEF 测试集 Macro-F1</b>（如 B42 43.81%）为离线研究指标，采用五等间隔窗口评估，<b>不是系统实时识别准确率</b>。</li>
        <li><b>WABAD cmAP / AUROC</b> 为跨站点外部验证指标，衡量排序能力，<b>不可与 Macro-F1 直接比较</b>。</li>
        <li>识别结果中的置信度是 182 类 softmax 分数，用于排序与比较，不是经校准的多标签概率。</li>
        <li>系统按 5 s 窗滑动并取概率平均，与离线单窗/多窗评估协议不同，两者数值不可混用。</li>
      </ul>
    </el-card>

    <el-card shadow="never" class="mb-card">
      <template #header><b>数据与模型来源</b></template>
      <ul class="list">
        <li>训练数据：BirdCLEF2024 train_audio（24,459 条，182 类）。</li>
        <li>外部验证：WABAD（Zenodo 15629388，CC BY 4.0），三站点 129 条录音 / 1,548 个 5 s 窗。</li>
        <li>Perch 2.0 编码器为第三方模型（Google），仅作特征提取，其预训练数据与 Xeno-Canto 的重叠风险未排除。</li>
        <li>自研 Mamba 权重、Perch-MLP 头、融合头均由本项目训练；权重 SHA256 记录于冻结清单。</li>
      </ul>
    </el-card>

    <el-card shadow="never" class="mb-card">
      <template #header><b>使用与权限</b></template>
      <ul class="list">
        <li>普通用户：单模型识别、多模型比较、查看历史记录与外部验证。</li>
        <li>管理员：额外可保存比较结果、管理设备与用户。</li>
        <li>所有识别记录与比较结果均按登录身份归属；请勿上传敏感或个人隐私音频。</li>
      </ul>
    </el-card>

    <p class="footer-note">
      MambaBird · 研究原型系统 · 识别结果仅供辅助参考，不构成野外调查或保护决策的唯一依据。
    </p>
  </div>
</template>

<script setup lang="ts"></script>

<style scoped>
.about-page { padding: 4px; }
.mb-card { margin-bottom: 16px; }
.list { margin: 0; padding-left: 18px; font-size: 13px; color: #555; line-height: 1.9; }
.footer-note { color: #999; font-size: 12px; text-align: center; margin-top: 18px; }
</style>
