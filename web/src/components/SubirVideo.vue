<script setup lang="ts">
import { ref } from 'vue'
import { subirVideo } from '../api'
import { numero } from '../formato'

const emit = defineEmits<{ cargado: [id: string] }>()
const avance = ref<number | null>(null)
const error = ref('')
const encima = ref(false)

async function subir(archivo?: File) {
  encima.value = false
  if (!archivo || avance.value !== null) return
  error.value = ''
  avance.value = 0
  try {
    emit('cargado', await subirVideo(archivo, (f) => (avance.value = f)))
  } catch (e) {
    error.value = (e as Error).message
  } finally {
    avance.value = null
  }
}

function elegido(evento: Event) {
  const entrada = evento.target as HTMLInputElement
  subir(entrada.files?.[0])
  entrada.value = ''
}
</script>

<template>
  <label
    class="zona"
    :class="{ encima }"
    @dragover.prevent="encima = true"
    @dragleave="encima = false"
    @drop.prevent="subir($event.dataTransfer?.files[0])"
  >
    <input type="file" accept=".mp4,.mov,.avi,.mkv" :disabled="avance !== null" @change="elegido" />
    <template v-if="avance === null">
      <strong>Subir un video</strong>
      <small>Arrastralo acá o hacé clic. MP4, MOV, AVI o MKV, hasta 1 GB.</small>
    </template>
    <template v-else>
      <strong>Subiendo… {{ numero(avance * 100) }} %</strong>
      <progress :value="avance" />
    </template>
  </label>
  <p v-if="error" class="alerta error" role="alert">{{ error }}</p>
</template>
