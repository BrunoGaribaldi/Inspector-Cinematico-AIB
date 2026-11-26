<script setup lang="ts">
import { onMounted, onUnmounted, ref } from 'vue'
import { detalle, listar, type Fila, type Inspeccion } from './api'
import Resultados from './components/Resultados.vue'
import SubirVideo from './components/SubirVideo.vue'
import { ESTADOS, nombre, numero, VEREDICTOS } from './formato'

const filas = ref<Fila[] | null>(null)
// El correo de aviso enlaza a una inspección: ?inspeccion=<id>
const elegida = ref<string | null>(new URLSearchParams(window.location.search).get('inspeccion'))
const inspeccion = ref<Inspeccion | null>(null)
const error = ref('')
let reloj: number | undefined

async function actualizar() {
  try {
    const primeraVez = filas.value === null
    filas.value = await listar()
    if (primeraVez && !filas.value.some((f) => f.id === elegida.value)) elegida.value = null
    elegida.value ??= filas.value[0]?.id ?? null
    const id = elegida.value
    const fila = filas.value.find((f) => f.id === id)
    const actual = inspeccion.value
    // Una inspección terminada no cambia: se pide de nuevo solo si hace falta
    if (id && (actual?.id !== id || actual.estado !== fila?.estado || fila.estado === 'procesando')) {
      const nueva = await detalle(id)
      if (elegida.value === id) inspeccion.value = nueva
    }
    error.value = ''
  } catch (e) {
    error.value = (e as Error).message
  }
}

async function refrescarSiempre() {
  await actualizar()
  reloj = window.setTimeout(refrescarSiempre, 3000)
}

function elegir(id: string) {
  elegida.value = id
  actualizar()
}

onMounted(refrescarSiempre)
onUnmounted(() => window.clearTimeout(reloj))
</script>

<template>
  <header>
    <h1>Inspecciones de AIB</h1>
    <p>Golpes por minuto y carrera del yugo a partir de un video de dron</p>
  </header>

  <p v-if="error" class="alerta error" role="alert">{{ error }}</p>

  <main>
    <aside>
      <SubirVideo @cargado="elegir" />
      <h2>Inspecciones</h2>
      <p v-if="filas === null" class="tenue">Cargando…</p>
      <p v-else-if="filas.length === 0" class="tenue">Todavía no llegó ningún video.</p>
      <ul v-else>
        <li v-for="f in filas" :key="f.id">
          <button :class="{ activa: f.id === elegida }" @click="elegir(f.id)">
            <span>{{ nombre(f.id) }}</span>
            <span v-if="f.veredicto" :class="['estado', f.veredicto]">{{ VEREDICTOS[f.veredicto].corto }}</span>
            <span v-else :class="['estado', f.estado]">
              {{ ESTADOS[f.estado] }}{{ f.estado === 'procesando' ? ` ${numero(f.progreso * 100)} %` : '' }}
            </span>
            <small v-if="f.estado === 'listo'">
              {{ f.spm === null ? 'SPM sin dato' : `${numero(f.spm, 2)} SPM` }}
            </small>
          </button>
        </li>
      </ul>
    </aside>

    <section>
      <Resultados v-if="inspeccion && inspeccion.id === elegida" :inspeccion="inspeccion" />
      <p v-else-if="elegida" class="tenue">Cargando…</p>
      <p v-else-if="filas" class="tenue">Subí un video para ver el resultado.</p>
    </section>
  </main>
</template>
