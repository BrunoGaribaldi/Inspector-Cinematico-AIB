/** Todas las llamadas a la API. */
export type Estado = 'en_cola' | 'procesando' | 'listo' | 'error'

export type Veredicto = 'apto' | 'revisar' | 'no_sirve'

export interface Fila {
  id: string
  estado: Estado
  progreso: number
  error: string | null
  spm: number | null
  carrera_px: number | null
  veredicto: Veredicto | null
}

export interface Resultado {
  veredicto?: Veredicto
  spm: number | null
  carrera_px: number | null
  pms_px: number | null
  pmi_px: number | null
  fps: number
  duracion_s: number
  cuadros_detectados_pct: number
  avisos: string[]
  series: { t: number[]; posicion: number[]; velocidad: number[]; aceleracion: number[] }
  /** Con qué posición se calcularon las curvas. Falta en las inspecciones viejas. */
  posicion?: { metodo: 'recortes' | 'detector' | null }
  imagenes: { pms: string | null; pmi: string | null }
  video?: string | null
}

export interface Inspeccion {
  id: string
  estado: Estado
  progreso: number
  resultado: Resultado | null
  error: string | null
}

const SIN_CONEXION = 'No se puede conectar con la API'

function mensaje(cuerpo: string, codigo: number): string {
  try {
    const detalle = JSON.parse(cuerpo).detail
    if (typeof detalle === 'string') return detalle
  } catch {
    // la respuesta no es JSON
  }
  return codigo >= 500 ? SIN_CONEXION : `Error ${codigo}`
}

async function pedir<T>(ruta: string): Promise<T> {
  let respuesta: Response
  try {
    respuesta = await fetch(ruta, { signal: AbortSignal.timeout(20_000) })
  } catch {
    throw new Error(SIN_CONEXION)
  }
  if (!respuesta.ok) throw new Error(mensaje(await respuesta.text(), respuesta.status))
  return respuesta.json()
}

export const listar = () => pedir<Fila[]>('/api/inspecciones')
export const detalle = (id: string) => pedir<Inspeccion>(`/api/inspecciones/${id}`)
export const urlImagen = (id: string, cual: 'pms' | 'pmi') => `/api/inspecciones/${id}/imagenes/${cual}`
export const urlVideo = (id: string) => `/api/inspecciones/${id}/video`

/** Con XMLHttpRequest porque fetch no informa el avance de la subida. */
export function subirVideo(archivo: File, progreso: (fraccion: number) => void): Promise<string> {
  return new Promise((resolver, rechazar) => {
    const pedido = new XMLHttpRequest()
    const formulario = new FormData()
    formulario.append('archivo', archivo)
    pedido.upload.onprogress = (e) => e.lengthComputable && progreso(e.loaded / e.total)
    pedido.onload = () =>
      pedido.status === 202
        ? resolver(JSON.parse(pedido.responseText).id)
        : rechazar(new Error(mensaje(pedido.responseText, pedido.status)))
    pedido.onerror = () => rechazar(new Error(SIN_CONEXION))
    pedido.open('POST', '/api/inspecciones')
    pedido.send(formulario)
  })
}
