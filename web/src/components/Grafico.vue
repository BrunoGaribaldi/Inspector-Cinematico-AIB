<script setup lang="ts">
import { computed } from 'vue'
import { numero } from '../formato'

const props = defineProps<{ titulo: string; unidad: string; t: number[]; valores: number[] }>()

const ANCHO = 800
const ALTO = 200
const IZQUIERDA = 60
const ABAJO = 22
const ARRIBA = 16

const dibujo = computed(() => {
  const { t, valores } = props
  if (t.length < 2) return null
  let min = Math.min(...valores)
  let max = Math.max(...valores)
  if (min === max) [min, max] = [min - 1, max + 1]
  const inicio = t[0]
  const fin = t[t.length - 1]
  const x = (v: number) => IZQUIERDA + ((v - inicio) / (fin - inicio)) * (ANCHO - IZQUIERDA - 8)
  const y = (v: number) => ARRIBA + ((max - v) / (max - min)) * (ALTO - ARRIBA - ABAJO)
  // El cero se marca solo si su etiqueta no pisa las de los extremos
  const ceroVisible = min < 0 && max > 0 && Math.min(Math.abs(y(0) - y(min)), Math.abs(y(0) - y(max))) > 14
  const lineasY = [max, min, ...(ceroVisible ? [0] : [])]
  return {
    puntos: t.map((v, i) => `${x(v).toFixed(1)},${y(valores[i]).toFixed(1)}`).join(' '),
    lineasY: lineasY.map((v) => ({ y: y(v), texto: numero(v) })),
    marcasX: [0, 1, 2, 3, 4].map((i) => inicio + ((fin - inicio) * i) / 4)
      .map((v) => ({ x: x(v), texto: `${numero(v)} s` })),
  }
})
</script>

<template>
  <figure class="grafico">
    <figcaption>{{ titulo }} <small>({{ unidad }})</small></figcaption>
    <svg v-if="dibujo" :viewBox="`0 0 ${ANCHO} ${ALTO}`" role="img" :aria-label="titulo">
      <g v-for="l in dibujo.lineasY" :key="l.y">
        <line class="guia" :x1="IZQUIERDA" :x2="ANCHO - 8" :y1="l.y" :y2="l.y" />
        <text :x="IZQUIERDA - 6" :y="l.y + 4" text-anchor="end">{{ l.texto }}</text>
      </g>
      <text v-for="(m, i) in dibujo.marcasX" :key="m.x" :x="m.x" :y="ALTO - 4"
            :text-anchor="i === 0 ? 'start' : i === 4 ? 'end' : 'middle'">{{ m.texto }}</text>
      <polyline :points="dibujo.puntos" />
    </svg>
    <p v-else class="tenue">Sin datos para graficar.</p>
  </figure>
</template>
