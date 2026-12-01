<template>
  <div class="login-page">
    <!-- 左侧:主题展示区 -->
    <section class="hero">
      <div class="hero-bg" />
      <div class="hero-inner">
        <div class="hero-logo">
          <svg viewBox="0 0 48 48" width="50" height="50" fill="none">
            <rect width="48" height="48" rx="14" fill="rgba(255,255,255,.14)" />
            <g stroke="#f3d48a" stroke-width="3" stroke-linecap="round">
              <path d="M10 24v0" />
              <path d="M16 18v12" />
              <path d="M22 12v24" />
              <path d="M28 17v14" />
              <path d="M34 21v6" />
              <path d="M39 24v0" />
            </g>
          </svg>
          <span>MambaBird</span>
        </div>

        <h1>听见林间的每一声鸟鸣</h1>
        <p class="hero-sub">鸟类声音识别与可视化系统</p>

        <!-- 猫头鹰 SVG -->
        <div class="bird-svg-container">
          <svg viewBox="40 190 1460 1170" xmlns="http://www.w3.org/2000/svg" class="bird-wave-svg" role="img" aria-label="猫头鹰与流动的声波">
            <defs>
              <linearGradient id="owl-body" x1="0.25" y1="0" x2="0.75" y2="1">
                <stop offset="0" stop-color="#fbe5a6"/><stop offset="0.38" stop-color="#f3c466"/>
                <stop offset="0.72" stop-color="#e9a23a"/><stop offset="1" stop-color="#d98424"/>
              </linearGradient>
              <linearGradient id="owl-belly" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#c7701f"/><stop offset="0.55" stop-color="#d98425"/><stop offset="1" stop-color="#f19a2b"/>
              </linearGradient>
              <linearGradient id="owl-wing" x1="0.2" y1="0" x2="0.8" y2="1">
                <stop offset="0" stop-color="#f9db8c"/><stop offset="0.5" stop-color="#efb552"/><stop offset="1" stop-color="#e48f2c"/>
              </linearGradient>
              <linearGradient id="owl-tuft" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#fdeab6"/><stop offset="1" stop-color="#f3c466"/>
              </linearGradient>
              <radialGradient id="owl-disc" cx="0.5" cy="0.5" r="0.5">
                <stop offset="0" stop-color="#fff0c6" stop-opacity="0.95"/><stop offset="1" stop-color="#f9dc92" stop-opacity="0.8"/>
              </radialGradient>
              <linearGradient id="owl-toe" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0" stop-color="#fbe4a0"/><stop offset="1" stop-color="#e49a33"/>
              </linearGradient>
              <linearGradient id="owl-tail" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0" stop-color="#e48a24"/><stop offset="1" stop-color="#c8701d"/>
              </linearGradient>
              <path id="owl-body-path" d="M772 232 C690 232 610 250 566 290 C506 342 456 440 456 570 C456 700 500 860 545 1000 L560 1075 L984 1075 L1000 1000 C1044 860 1090 700 1090 570 C1090 440 1038 342 978 290 C934 250 854 232 772 232 Z"/>
              <clipPath id="owl-clip"><use href="#owl-body-path"/></clipPath>

              <g id="owl-wing-l">
                <path d="M466 566 C545 560 612 604 642 684 C658 744 652 806 628 866 L596 852 C618 790 616 702 590 642 C560 598 512 576 466 580 Z" fill="#12503a"/>
                <path d="M466 580 C424 640 402 760 404 836 C412 900 430 962 456 1016 C500 972 562 922 598 852 C618 790 616 702 590 642 C560 598 512 576 466 580 Z" fill="url(#owl-wing)"/>
                <path d="M520 736 C484 774 446 804 416 832 C456 828 498 802 520 736 Z" fill="#c9772a" opacity="0.55"/>
                <path d="M482 880 C510 930 486 990 458 1014 C436 960 450 920 482 880 Z" fill="#d98a2e" opacity="0.7"/>
              </g>
              <g id="owl-tuft-l">
                <path d="M455 218 C460 262 492 300 530 326 L520 304 C494 280 476 252 471 228 Z" fill="#12503a"/>
                <path d="M453 208 C530 224 610 262 668 318 C714 362 750 402 772 440 C706 440 628 418 566 372 C508 326 468 270 453 208 Z" fill="url(#owl-tuft)"/>
              </g>
              <g id="owl-toes-l">
                <path d="M562 1084 C562 1060 612 1060 612 1086 C614 1122 600 1152 580 1176 C566 1152 562 1118 562 1084 Z" fill="url(#owl-toe)"/>
                <path d="M616 1076 C616 1052 668 1052 668 1078 C670 1116 656 1148 636 1176 C622 1148 616 1112 616 1076 Z" fill="url(#owl-toe)"/>
                <path d="M672 1080 C672 1058 720 1058 720 1082 C722 1114 708 1142 690 1168 C678 1142 672 1112 672 1080 Z" fill="url(#owl-toe)"/>
                <g fill="none" stroke="#c9771f" stroke-width="3.5" stroke-linecap="round" opacity="0.75">
                  <path d="M594 1098 C598 1124 594 1146 584 1166"/><path d="M648 1094 C652 1122 648 1146 640 1166"/><path d="M702 1098 C706 1120 702 1140 694 1158"/>
                </g>
              </g>

              <linearGradient id="owl-flow" gradientUnits="userSpaceOnUse" x1="72" y1="0" x2="1472" y2="0">
                <stop offset="0" stop-color="#e3982f" />
                <stop offset="0.4" stop-color="#eab04a" />
                <stop offset="0.5" stop-color="#fff3c4" />
                <stop offset="0.6" stop-color="#eab04a" />
                <stop offset="1" stop-color="#e3982f" />
                <animateTransform attributeName="gradientTransform" type="translate" from="-1400 0" to="1400 0" dur="3.6s" repeatCount="indefinite" />
              </linearGradient>
            </defs>

            <!-- 身体 -->
            <use href="#owl-body-path" fill="url(#owl-body)"/>
            <g clip-path="url(#owl-clip)">
              <path d="M600 860 C672 886 740 940 772 1010 C804 940 872 886 944 860 L1010 1000 L1000 1080 L548 1080 L540 1000 Z" fill="url(#owl-belly)" opacity="0.92"/>
              <path d="M556 1000 C620 940 700 930 772 992 C844 930 924 940 988 1000" fill="none" stroke="#f3b04c" stroke-width="5" opacity="0.35" stroke-linecap="round"/>
            </g>

            <!-- 面盘 -->
            <circle cx="640" cy="435" r="132" fill="url(#owl-disc)"/>
            <circle cx="904" cy="435" r="132" fill="url(#owl-disc)"/>

            <!-- 耳羽 -->
            <use href="#owl-tuft-l"/>
            <use href="#owl-tuft-l" transform="translate(1544 0) scale(-1 1)"/>

            <!-- 眼睛 -->
            <g class="owl-eyes" fill="#12503a">
              <path d="M609 396 C640 412 668 410 694 414 C702 442 690 468 656 469 C624 469 604 440 609 396 Z"/>
              <path d="M935 396 C904 412 876 410 850 414 C842 442 854 468 888 469 C920 469 940 440 935 396 Z"/>
            </g>
            <!-- 喙 -->
            <path d="M772 456 C792 472 806 496 801 518 C796 544 782 572 772 598 C762 572 748 544 743 518 C738 496 752 472 772 456 Z" fill="#12503a"/>

            <!-- 胸前声波（动画） -->
            <g class="chest-bars" fill="#c98425">
              <rect v-for="(c, i) in chestBars" :key="'c' + i" class="chest-bar" :x="c.x" :y="c.y" :width="c.w" :height="c.h" rx="3" :style="{ animationDelay: (i * 0.14 - 1.8).toFixed(2) + 's' }" />
            </g>
            <!-- 翅膀 -->
            <use href="#owl-wing-l"/>
            <use href="#owl-wing-l" transform="translate(1544 0) scale(-1 1)"/>

            <!-- 尾羽 -->
            <path d="M620 1182 L866 1182 L862 1234 L792 1300 Q772 1312 752 1300 L636 1250 Q612 1238 620 1182 Z" fill="url(#owl-tail)"/>
            <!-- 树枝（暗色横梁） -->
            <rect x="478" y="1090" width="588" height="78" rx="20" fill="#0c3a2a" opacity="0.7" />
            <!-- 树枝上流动的声波虚线 -->
            <line class="branch-flow" x1="486" y1="1141" x2="1058" y2="1141" stroke="url(#owl-flow)" stroke-width="9" stroke-linecap="round" stroke-dasharray="46 26" />
            <!-- 爪 -->
            <use href="#owl-toes-l"/>
            <use href="#owl-toes-l" transform="translate(1544 0) scale(-1 1)"/>
            <!-- 左右延伸的流动声波（树枝） -->
            <g class="wave-bars" fill="url(#owl-flow)">
              <rect v-for="(b, i) in waveBars" :key="'w' + i" class="wave-bar" :x="b.x" :y="b.y" :width="b.w" :height="b.h" :rx="Math.min(b.w, b.h) / 2" :style="barStyle(b)" />
            </g>
          </svg>
        </div>
      </div>
    </section>

    <!-- 右侧:表单 -->
    <section class="panel">
      <div class="card">
        <div class="switch">
          <button :class="{active: mode === 'login'}" @click="setMode('login')">登录</button>
          <button :class="{active: mode === 'register'}" @click="setMode('register')">注册</button>
          <i class="slider" :class="mode" />
        </div>

        <h2>{{ mode === 'login' ? '欢迎回来' : '创建账号' }}</h2>
        <p class="tip">
          {{
            mode === 'login'
              ? '登录后即可上传音频、查看识别记录与鸟类科普'
              : '注册账号为普通用户；管理员账号由后台预置'
          }}
        </p>

        <el-form
          ref="formRef"
          :model="form"
          :rules="rules"
          size="large"
          label-position="top"
          @submit.prevent="submit"
        >
          <el-form-item label="用户名" prop="username">
            <el-input
              v-model.trim="form.username"
              placeholder="请输入用户名"
              :prefix-icon="User"
              clearable
            />
          </el-form-item>
          <el-form-item label="密码" prop="password">
            <el-input
              v-model="form.password"
              type="password"
              placeholder="请输入密码"
              :prefix-icon="Lock"
              show-password
            />
          </el-form-item>
          <el-form-item v-if="mode === 'register'" label="确认密码" prop="confirmPwd">
            <el-input
              v-model="form.confirmPwd"
              type="password"
              placeholder="请再次输入密码"
              :prefix-icon="Lock"
              show-password
              @keyup.enter="submit"
            />
          </el-form-item>

          <el-button class="submit" type="primary" native-type="submit" :loading="loading">
            {{ mode === 'login' ? '登 录' : '注 册' }}
          </el-button>
        </el-form>

        <p class="foot">MambaBird · 鸟类声音分类识别系统</p>
      </div>
    </section>
  </div>
</template>

<script setup lang="ts">
import { computed, reactive, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { ElMessage, type FormInstance, type FormRules } from 'element-plus'
import { Lock, User } from '@element-plus/icons-vue'
import { login, register } from '@/utils/auth' // 恢复接口导入

const route = useRoute()
const router = useRouter()

const mode = ref<'login' | 'register'>('login')
const loading = ref(false)
const formRef = ref<FormInstance>()
const form = reactive({
  username: '',
  password: '',
  confirmPwd: ''
})

/* ---------------- 猫头鹰树枝：流动的声波 ---------------- */
interface Bar {
  x: number
  y: number
  w: number
  h: number
}

const AXIS_SUM = 1544
const WAVE_PERIOD = 2.4 

const leftBars: Bar[] = [
  { x: 72, y: 1105, w: 113, h: 63 },
  { x: 200, y: 1045, w: 30, h: 155 },
  { x: 248, y: 1010, w: 28, h: 240 },
  { x: 292, y: 930, w: 28, h: 418 },
  { x: 335, y: 1010, w: 24, h: 240 },
  { x: 370, y: 1055, w: 22, h: 160 },
  { x: 410, y: 1075, w: 25, h: 90 },
  { x: 450, y: 1105, w: 28, h: 63 }
]
const waveBars: Bar[] = leftBars.flatMap((b) => [b, { ...b, x: AXIS_SUM - b.x - b.w }])

const chestBars: Bar[] = [
  { x: 676, y: 758, w: 6, h: 18 },
  { x: 690, y: 742, w: 6, h: 44 },
  { x: 716, y: 712, w: 6, h: 98 },
  { x: 746, y: 690, w: 6, h: 150 },
  { x: 779, y: 660, w: 7, h: 246 },
  { x: 813, y: 694, w: 6, h: 138 },
  { x: 843, y: 718, w: 6, h: 92 },
  { x: 868, y: 750, w: 6, h: 34 },
  { x: 883, y: 760, w: 6, h: 18 }
]

function barStyle(b: Bar) {
  const t = (b.x + b.w / 2) / AXIS_SUM
  return { animationDelay: `${(t * 1.8 - WAVE_PERIOD).toFixed(2)}s` }
}

const rules = computed<FormRules>(() => ({
  username: [
    { required: true, message: '请输入用户名', trigger: 'blur' },
    { min: 3, max: 32, message: '用户名长度3~32位', trigger: 'blur' },
    {
      pattern: /^[a-zA-Z0-9_.\-]+$/,
      message: '只能包含字母、数字、下划线、点、短横线',
      trigger: 'blur'
    }
  ],
  password: [
    { required: true, message: '请输入密码', trigger: 'blur' },
    { min: 6, message: '密码至少6位', trigger: 'blur' }
  ],
  confirmPwd: [
    { required: true, message: '请再次输入密码', trigger: 'blur' },
    {
      validator: (_, value, callback) => {
        if (value !== form.password) callback(new Error('两次密码不一致'))
        else callback()
      },
      trigger: 'blur'
    }
  ]
}))

function setMode(m: 'login' | 'register') {
  mode.value = m
  form.password = ''
  form.confirmPwd = ''
  formRef.value?.clearValidate()
}

// 恢复真实的 API 调用
async function submit() {
  if (!formRef.value) return
  const ok = await formRef.value.validate().catch(() => false)
  if (!ok) return
  loading.value = true
  try {
    let user;
    if (mode.value === 'login') {
      user = await login(form.username, form.password)
    } else {
      user = await register(form.username, form.password)
    }
    ElMessage.success(`你好，${user.username}`)
    
    const redirect = typeof route.query.redirect === 'string' ? route.query.redirect : '/overview'
    await router.replace(redirect.startsWith('/') && !redirect.startsWith('//') ? redirect : '/overview')
  } catch (err: any) {
    // 如果你封装的 axios 有拦截器统一报错，这里可以留空
  } finally {
    loading.value = false
  }
}
</script>

<style scoped>
.login-page {
  min-height: 100vh;
  display: grid;
  grid-template-columns: 1.15fr 1fr;
  background: var(--mb-bg);
}

/* ---------- 左侧 ---------- */
.hero {
  position: relative;
  overflow: hidden;
  color: #fff;
  display: flex;
  align-items: center;
  padding: 56px 64px;
}
.hero-bg {
  position: absolute;
  inset: 0;
  background:
    radial-gradient(900px 500px at 15% 10%, rgba(217, 164, 65, 0.22), transparent 60%),
    radial-gradient(700px 500px at 90% 90%, rgba(90, 169, 138, 0.35), transparent 60%),
    linear-gradient(160deg, var(--mb-green-950), var(--mb-green-800) 60%, var(--mb-green-700));
}
.hero-inner {
  position: relative;
  max-width: 560px;
  width: 100%;
}
.hero-logo {
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 28px;
  font-weight: 700;
  letter-spacing: 0.5px;
  margin-bottom: 48px;
}
.hero h1 {
  margin: 0;
  font-size: 40px;
  line-height: 1.25;
  font-weight: 700;
  letter-spacing: 1px;
}
.hero-sub {
  margin: 12px 0 28px;
  font-size: 17px;
  color: rgba(255, 255, 255, 0.7);
}

/* ---------- 猫头鹰 + 流动声波 ---------- */
.bird-svg-container {
  width: 100%;
  display: flex;
  justify-content: center;
  margin-top: 8px;
}
.bird-wave-svg {
  width: 100%;
  max-width: 540px;
  height: auto;
  overflow: visible;
  filter: drop-shadow(0 10px 28px rgba(0, 0, 0, 0.28));
}

.wave-bar {
  transform-box: fill-box;
  transform-origin: center;
  animation: bar-flow 2.4s ease-in-out infinite;
}
@keyframes bar-flow {
  0%, 100% { transform: scaleY(0.5); }
  50% { transform: scaleY(1.04); }
}

.branch-flow {
  animation: dash-flow 1.4s linear infinite;
}
@keyframes dash-flow {
  to { stroke-dashoffset: -72; }
}

.chest-bar {
  transform-box: fill-box;
  transform-origin: center;
  animation: chest-pulse 1.8s ease-in-out infinite;
}
@keyframes chest-pulse {
  0%, 100% { transform: scaleY(0.6); }
  50% { transform: scaleY(1); }
}

.owl-eyes path {
  transform-box: fill-box;
  transform-origin: center;
  animation: owl-blink 5.5s ease-in-out infinite;
}
@keyframes owl-blink {
  0%, 92%, 100% { transform: scaleY(1); }
  95% { transform: scaleY(0.08); }
}

@media (prefers-reduced-motion: reduce) {
  .wave-bar, .branch-flow, .chest-bar, .owl-eyes path {
    animation: none;
  }
}

/* ---------- 右侧 ---------- */
.panel {
  display: grid;
  place-items: center;
  padding: 32px;
}
.card {
  width: 100%;
  max-width: 420px;
  padding: 36px;
  background: var(--mb-surface);
  border: 1px solid var(--mb-border);
  border-radius: 20px;
  box-shadow: var(--mb-shadow-hover);
}
.switch {
  position: relative;
  display: grid;
  grid-template-columns: 1fr 1fr;
  padding: 4px;
  margin-bottom: 26px;
  border-radius: 12px;
  background: var(--mb-green-50);
}
.switch button {
  position: relative;
  z-index: 1;
  height: 38px;
  border: 0;
  background: transparent;
  font-size: 15px;
  font-weight: 600;
  color: var(--mb-text-2);
  cursor: pointer;
  transition: color 0.2s;
}
.switch button.active {
  color: var(--mb-green-800);
}
.switch .slider {
  position: absolute;
  top: 4px;
  left: 4px;
  width: calc(50% - 4px);
  height: 38px;
  border-radius: 9px;
  background: #fff;
  box-shadow: 0 2px 8px rgba(15, 45, 36, 0.1);
  transition: transform 0.25s ease;
}
.switch .slider.register {
  transform: translateX(calc(100% + 0px));
}
.card h2 {
  margin: 0 0 6px;
  font-size: 24px;
  color: var(--mb-green-900);
}
.tip {
  margin: 0 0 22px;
  font-size: 13px;
  line-height: 1.6;
  color: var(--mb-text-3);
}
.submit {
  width: 100%;
  height: 46px;
  margin-top: 6px;
  font-size: 16px;
  letter-spacing: 4px;
  border-radius: 10px;
  background: linear-gradient(135deg, var(--mb-green-600), var(--mb-primary));
  border: 0;
}
.foot {
  margin-top: 24px;
  text-align: center;
  font-size: 12px;
  color: var(--mb-text-3);
}

@media (max-width: 900px) {
  .login-page {
    grid-template-columns: 1fr;
  }
  .hero {
    display: none;
  }
  .panel {
    background: linear-gradient(160deg, var(--mb-green-950), var(--mb-green-800) 60%, var(--mb-green-700));
  }
}
</style>