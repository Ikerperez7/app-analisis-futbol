# Pizarra Táctica · App de análisis de fútbol

Proyecto de la asignatura **Tecnología** (INEF · Universidade da Coruña). Grupo: Iker, Raúl y Mateo.

Aplicación web para analizar un equipo de fútbol:
- jugadas a balón parado y de juego abierto, dibujadas en una pizarra y con su vídeo;
- asistente que crea la pizarra de una jugada a partir de su vídeo (detección automática de jugadores y balón);
- informe del rival, descargable en PDF;
- resultados y estadísticas calculadas (puntos, % en casa y fuera, goles por fase y por minuto);
- datos físicos GPS de entrenos y partidos;
- vista de entrenador y vista de jugador.

## Cómo está hecha

| Parte | Herramienta | Qué hace |
|---|---|---|
| Código | **GitHub** (este repositorio) | Guarda el código de la app (`public/index.html`) |
| Base de datos | **Supabase** (PostgreSQL) | Guarda los datos en las 9 tablas del modelo EC |
| Vídeos | **Supabase Storage** (almacén `videos`) | Guarda los vídeos de las jugadas; la tabla `jugada` guarda su enlace en `video` |
| Fotos | **Supabase Storage** (almacén `fotos`) | Guarda las fotos de los jugadores; la tabla `jugador` guarda su enlace en `foto` |
| Publicación | **Cloudflare** (Workers) | Publica la carpeta `public` en una URL; se actualiza sola con cada cambio en GitHub (`wrangler.jsonc`) |

## Del modelo entidad-correspondencia a las tablas

- **5 entidades → 5 tablas:** `jugador`, `equipo`, `partido`, `entrenamiento`, `jugada`.
- **Regla 6 (correspondencias m:n) → 4 tablas:** `realiza` (jugador–entrenamiento), `juega` (jugador–partido), `disputa` (equipo–partido) y `participa` (jugador–jugada). Su clave primaria está formada por las claves de las dos entidades.
- **Regla 4 (1:n con el lado n obligatorio):** *contiene* y *ejecuta* no generan tabla propia. Las claves `cod_partido` y `cod_equipo` pasan a la tabla `jugada` como claves foráneas.

Las estadísticas no se guardan: la app las calcula a partir de estos datos.

El diagrama del modelo (`public/modelo/modelo-ec.png`) y su JSON para el Editor E-R (`public/modelo/modelo-ec.json`) se pueden ver y descargar en la pestaña **Base de datos** de la app.

## Seguridad

Las tablas tienen RLS (*Row Level Security*) activado:
- Cualquiera puede **consultar** los datos.
- Solo un usuario con **sesión iniciada** (el entrenador) puede añadir, editar o borrar.

La clave que aparece en `public/index.html` es la clave **publicable** de Supabase. Es pública a propósito y solo permite lo que dejan las reglas RLS.

Los vídeos y las fotos siguen las mismas reglas: cualquiera puede verlos, pero solo se pueden subir o borrar con sesión iniciada (máximo 50 MB por vídeo; las fotos se reducen solas a 600 px).

## Asistente «Crear desde vídeo»

Archivo: `public/asistente-video.js`. Todo se ejecuta en el navegador; el vídeo no se envía a ningún servidor.

1. El entrenador marca en el vídeo el momento inicial y el final de la jugada.
2. Calibración: marca 4 puntos reconocibles del campo en el vídeo y los mismos en la pizarra. Con ellos se calcula una **homografía**, que convierte cada punto de la imagen en metros del campo (105 × 68).
3. El modelo **YOLOv8n** (`public/models/yolov8n.onnx`, ejecutado con ONNX Runtime Web) detecta personas y balón. Cada fotograma se analiza entero y en trozos para encontrar a los jugadores pequeños de un plano de televisión.
4. Los jugadores se separan en dos equipos por el tono del color de la camiseta (k-medias) y se emparejan entre el inicio y el final para crear las flechas de movimiento. El balón genera la flecha de pase o de tiro (si no se detecta, el entrenador lo marca tocándolo).
5. El resultado es un borrador que se puede corregir en la pizarra.

Modelo YOLOv8n © Ultralytics (licencia AGPL-3.0), en la versión ONNX del proyecto `Hyuto/yolov8-onnxruntime-web`.
