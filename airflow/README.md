# Ciclo de vida en Airflow

```sh
docker compose -p taller-airflow -f airflow/compose.yaml up --build -d
```

Abrir http://localhost:5116. Usuario local `demo`; SimpleAuth genera su contraseña en `/opt/airflow/simple_auth_manager_passwords.json.generated`, dentro del contenedor. Consultarla localmente, no publicarla. Este perfil es para desarrollo en localhost. La contraseña de Postgres es de desarrollo (`local-airflow-only`); para usar otra, copiar `.env.example` a `.env` y rellenar `AIRFLOW_DB_PASSWORD` antes del primer arranque.

El DAG `taller_model_lifecycle` está pausado inicialmente. Su configuración permite precio base (`1.0`) o subida del 20 % (`1.2`). Genera las órdenes si no existen y entrena un modelo inicial si falta. Después simula una semana de peticiones: las hace pasar por el champion y las guarda en el mismo registro que llena la API (`artifacts/predictions`); en producción esta tarea sobra. La deriva compara esa ventana de siete días con los datos del champion y elige la rama de reentrenamiento o la de omisión. El reentrenamiento usa el escenario del parámetro y no repite la medición de la deriva. Al final se registra la versión que superó la validación fija y el error antes y después con las facturas de esas órdenes.

Desde la interfaz se puede lanzar el DAG con `{"price_factor":1.2}`. Si permanece en cola porque está pausado, activarlo durante la prueba y volver a pausarlo al terminar; al activarlo puede quedar pendiente una ejecución semanal de su calendario. `catchup=false` evita recuperar todo el histórico, pero no anula el intervalo actual.

Los procesos de ML se ejecutan en un entorno Python separado del de Airflow. Los volúmenes `shared`, `metadata` y `airflow_home` conservan modelos, datos, resultados e historial. El primer recorrido completo local tardó aproximadamente un minuto después de construir la imagen. Tras reentrenar, la referencia pasa a ser la ventana con los precios nuevos: otra ejecución con el mismo escenario no detecta deriva y toma la rama de omisión.

Parar conservando resultados: `docker compose -p taller-airflow -f airflow/compose.yaml stop`. Borrar el entorno de esta demo: `docker compose -p taller-airflow -f airflow/compose.yaml down -v`. La segunda orden elimina sus volúmenes y su historial.

Evidencias de la ejecución del 15-nov, con la versión anterior del DAG (siete tareas, sin registro de peticiones): `docs/airflow-task-states.json`, `docs/airflow-market-result.json` y la captura `docs/airflow.jpg`.
