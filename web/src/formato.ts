import type { Estado, Veredicto } from './api'

export const ESTADOS: Record<Estado, string> = {
  en_cola: 'En cola',
  procesando: 'Procesando',
  listo: 'Listo',
  error: 'Error',
}

export const VEREDICTOS: Record<Veredicto, { corto: string; largo: string }> = {
  apto: { corto: 'Apto', largo: 'Video apto para la inspección' },
  revisar: { corto: 'Revisar', largo: 'Revisar: hay avisos sobre la medición' },
  no_sirve: { corto: 'No sirve', largo: 'El video no sirve para la inspección' },
}

export const numero = (v: number | null, decimales = 0) =>
  v === null ? 'sin dato' : v.toLocaleString('es-AR', { maximumFractionDigits: decimales })

/** Los id llevan la fecha y la hora: TESTEO_MVP-20261125-131410-4a3f01 */
export function nombre(id: string): string {
  const m = id.match(/(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-/)
  return m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}:${m[5]}:${m[6]}` : id
}
