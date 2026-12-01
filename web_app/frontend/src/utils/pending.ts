import { ref } from 'vue'

/**
 * 顶栏"上传识别"按钮选好文件后放到这里,再跳转识别页;
 * 识别页挂载时(或此值变化时)取走并清空。
 */
export const pendingUpload = ref<File | null>(null)