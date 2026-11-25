import type { Estado } from './api'

export const ESTADOS: Record<Estado, string> = {
  en_cola: 'En cola',
  procesando: 'Procesando',
  listo: 'Listo',
  error: 'Error',
}

export const numero = (v: number | null, decimales = 0) =>
  v === null ? 'sin dato' : v.toLocaleString('es-AR', { maximumFractionDigits: decimales })

/** Los id empiezan con la fecha y la hora: 20261125-131410-4a3f01 */
export function nombre(id: string): string {
  const m = id.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})(\d{2})-/)
  return m ? `${m[3]}/${m[2]}/${m[1]} ${m[4]}:${m[5]}:${m[6]}` : id
}
