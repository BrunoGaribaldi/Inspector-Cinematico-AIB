<script setup lang="ts">
import { computed } from 'vue'
import { urlImagen, urlVideo, type Inspeccion } from '../api'
import { ESTADOS, nombre, numero, VEREDICTOS } from '../formato'
import Grafico from './Grafico.vue'

const props = defineProps<{ inspeccion: Inspeccion }>()

const tarjetas = computed(() => {
  const r = props.inspeccion.resultado
  if (!r) return []
  return [
    { titulo: 'Golpes por minuto', valor: numero(r.spm, 2), unidad: 'SPM' },
    { titulo: 'Carrera', valor: numero(r.carrera_px), unidad: 'px' },
    { titulo: 'Punto muerto superior', valor: numero(r.pms_px), unidad: 'px' },
    { titulo: 'Punto muerto inferior', valor: numero(r.pmi_px), unidad: 'px' },
    { titulo: 'Cuadros con yugo', valor: numero(r.cuadros_detectados_pct, 1), unidad: '%' },
    { titulo: 'Duración', valor: numero(r.duracion_s, 1), unidad: 's' },
  ]
})

const POSICION = {
  recortes: 'Las curvas usan la posición afinada, sin el movimiento de la cámara.',
  detector: 'Las curvas usan la posición del detector, sin el movimiento de la cámara.',
}

const FOTOS = [
  { cual: 'pms', titulo: 'Punto muerto superior' },
  { cual: 'pmi', titulo: 'Punto muerto inferior' },
] as const
</script>

<template>
  <h2>{{ nombre(inspeccion.id) }}</h2>

  <div v-if="inspeccion.estado === 'error'" class="alerta error" role="alert">
    {{ inspeccion.error }}
  </div>

  <div v-else-if="!inspeccion.resultado" class="espera">
    <strong>{{ ESTADOS[inspeccion.estado] }}</strong>
    <progress v-if="inspeccion.estado === 'procesando'" :value="inspeccion.progreso" />
    <small>El resultado aparece solo cuando termina.</small>
  </div>

  <template v-else>
    <p v-if="inspeccion.resultado.veredicto" :class="['veredicto', inspeccion.resultado.veredicto]"
       :role="inspeccion.resultado.veredicto === 'no_sirve' ? 'alert' : undefined">
      {{ VEREDICTOS[inspeccion.resultado.veredicto].largo }}
    </p>
    <p v-for="aviso in inspeccion.resultado.avisos" :key="aviso" class="alerta aviso">{{ aviso }}</p>

    <dl class="tarjetas">
      <div v-for="t in tarjetas" :key="t.titulo">
        <dt>{{ t.titulo }}</dt>
        <dd>{{ t.valor }}<span v-if="t.valor !== 'sin dato'"> {{ t.unidad }}</span></dd>
      </div>
    </dl>

    <figure v-if="inspeccion.resultado.video">
      <figcaption>Detección del yugo <small>(naranja: YOLO · azul: plantilla)</small></figcaption>
      <video :src="urlVideo(inspeccion.id)" controls loop muted playsinline preload="metadata" />
    </figure>

    <p v-if="inspeccion.resultado.posicion?.metodo" class="nota">
      {{ POSICION[inspeccion.resultado.posicion.metodo] }}
    </p>
    <Grafico titulo="Posición (arriba positivo)" unidad="px"
             :t="inspeccion.resultado.series.t" :valores="inspeccion.resultado.series.posicion" />
    <Grafico titulo="Velocidad" unidad="px/s"
             :t="inspeccion.resultado.series.t" :valores="inspeccion.resultado.series.velocidad" />
    <Grafico titulo="Aceleración" unidad="px/s²"
             :t="inspeccion.resultado.series.t" :valores="inspeccion.resultado.series.aceleracion" />

    <div class="fotos">
      <template v-for="f in FOTOS" :key="f.cual">
        <figure v-if="inspeccion.resultado.imagenes[f.cual]">
          <a :href="urlImagen(inspeccion.id, f.cual)" target="_blank">
            <img :src="urlImagen(inspeccion.id, f.cual)" :alt="f.titulo" />
          </a>
          <figcaption>{{ f.titulo }}</figcaption>
        </figure>
      </template>
    </div>
  </template>
</template>
