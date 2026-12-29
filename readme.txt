ESQUEMA EXPLICATORIO DE QuantTradingApp
=====================================

FLUJO GENERAL
-------------

config/settings.py
        |
        v
Market_Data_Feed.py
Descarga datos OHLCV + Euribor
        |
        v
Indicadores y rentabilidades
RSI, Euribor, DDN, Sharpe/correlacion
        |
        v
WalkForwardTraining.py
Entrenamiento walk-forward
        |
        v
Parametros optimizados
trained_models/params_train.csv
config/training_settings.json
        |
        v
Strategy.py
Combinacion de sistemas Markowitz
        |
        v
Pesos de cartera y posiciones objetivo
        |
        v
Restricciones de exposicion y volatilidad
        |
        v
Backtest secuencial
Backtest_Class.py
        |
        +---------------------------+
        v                           v
Streamlit app.py              trading_bot.py
Visualizacion                  Notificacion Telegram


1. CONFIGURACION
----------------

La configuracion principal se encuentra en config/settings.py.

Activos incluidos:
- ES=F: futuro del S&P 500.
- NQ=F: futuro del Nasdaq.
- GC=F: futuro del oro.
- CL=F: futuro del petroleo.
- EURUSD=X: tipo de cambio euro/dolar.
- BTC-USD: bitcoin.
- cash: efectivo remunerado segun Euribor.

Configuracion general:
- Inicio del entrenamiento: 1996-01-01.
- Inicio de la operacion mostrada: 2017-01-01.
- Horizonte adicional de posiciones: add_days = 5.
- Volatilidad objetivo: aproximadamente 11 %.
- Exposicion maxima: 2.5.
- Maximo de 6 contratos en la configuracion de trading actual.
- Comisiones, multiplicadores y margin rate por activo.

Las configuraciones derivadas se cargan desde:
- config/training_settings.json despues del entrenamiento.
- config/trading_settings.py cuando se ejecuta la aplicacion o el bot.


2. DATOS
--------

Market_Data_Feed.py contiene las clases Data e Indicators.

DATA

Data realiza las siguientes tareas:
- Descarga precios desde Yahoo Finance.
- Utiliza datos CSV historicos cuando son necesarios.
- Conserva Open, High, Low, Close y volumen.
- Elimina indices duplicados y valores inexistentes.
- Reindexa y rellena datos de mercados con calendarios diferentes.
- Une el EURIBOR a 1 ano a la serie de precios.
- Construye la rentabilidad diaria de cada activo.
- Calcula los cierres en euros y el tipo EUR/USD.
- Amplia el horizonte con cinco dias adicionales para estimar posiciones futuras.
- Guarda una copia de precios en data/price_cache.parquet.
- Puede trabajar sin internet si offline esta habilitado.

Data_Ind_Feed une la clase Data con los indicadores y devuelve:
- data: cierres, rentabilidades y datos OHLC.
- indicators_dict: RSI y los factores adicionales usados por la estrategia.


INDICADORES

Indicators calcula varios factores por activo:

RSI:
- Calcula RSI sobre rentabilidades acumuladas.
- Detecta niveles altos o bajos.
- Mantiene la señal durante una ventana configurable.
- Se utiliza para modular las posiciones Markowitz.

Euribor:
- Calcula el rendimiento de efectivo.
- Puede activar o desactivar el peso relativo del cash.
- Se utiliza para comparar la rentabilidad libre de riesgo.

DDN:
- Calcula factores basados en caidas de activos.
- Permite reducir exposicion o aumentar el peso de activos que recuperan.

Sharpe/correlacion:
- Normaliza historico de rentabilidades.
- Calcula una metrica tipo Sharpe en ventanas rodantes.
- Compara esa metrica con indicadores historicos mediante correlacion.

Los factores se multiplican en una matriz combinada llamada comb_weights.
Esa matriz mide cuanto peso conservar o ajustar en cada activo y dia.


3. ENTRENAMIENTO
----------------

Training_Markowitz.py es el punto de entrada del entrenamiento.

Su flujo es:
1. Cargar datos e indicadores.
2. Crear ventanas temporales train/test.
3. Optimizar parametros para cada ventana.
4. Aplicar post-optimizacion.
5. Ejecutar el test.
6. Aplicar restricciones de posicion.
7. Ejecutar el backtest.
8. Guardar resultados y posiciones.

WALK-FORWARD TRAINING

WalkForwardTraining.py divide la serie historica en bloques.

- train_length: 245 * 7 dias.
- train_length_min: 245 * 3 dias.
- test_length: periodo anual, mensual, semanal o trimestral segun configuracion.
- Cada bloque vuelve a entrenar con datos anteriores.
- Solo se aplica el modelo a periodos posteriores.

Parametros entrenados:
- Volatilidad objetivo.
- Limite de suma de pesos.
- Ventanas Markowitz rapida, media y lenta.
- Multiplicadores y umbrales.
- Parametros RSI.

Si settings['params'] contiene parametros, el sistema prueba combinaciones
en torno a los valores anteriores y selecciona la combinacion con menor score.

TRAININGANALYTICS

Los parametros se evaluan usando rentabilidad y riesgo.
El score no usa un unico resultado simple: combina medidas como:
- Rentabilidad anualizada.
- Volatilidad.
- Drawdown.
- Ratio resultado/riesgo.

POST-OPTIMIZACION

Despues del entrenamiento se aplican dos ajustes principales:

VolatilityAdjuster:
- Compara la volatilidad realizada con la volatilidad objetivo.
- Cambia el factor de posicion para subir o bajar exposicion.

KellyAdjuster:
- Ajusta el factor segun la estabilidad de las rentabilidades.
- Reduce posiciones cuando el sistema pierde consistencia.

El factor final utilizado es:

post_factor = kelly_factor * vol_factor

Los parametros post-optimizados se guardan en:
- trained_models/params_train.csv


4. SISTEMAS DE PORTFOLIO
------------------------

Strategy.py combina varias metodologias y no depende de una sola Markowitz.

4.1 MARKOWITZ CLASICO CON SCIPY

RollingMarkowitzWeights calcula pesos usando datos historicos rodantes.

Ventanas actuales:
- Rapida: 44 dias.
- Media: 180 dias.
- Lenta: 360 dias.

Para cada ventana:
- Calcula la matriz de covarianza.
- Optimiza una funcion objetivo.
- Limita volatilidad.
- Respeta limites superior e inferior por activo.
- Respeta limites diarios ajustados por CAGR.

La optimizacion puede tener tres horizontes:
- Rebalanceo semanal.
- Rebalanceo mensual.

Los tres resultados se combinan por media ponderada.


4.2 MARKOWITZ VECTORIZADO

Markowitz_Vectorized.py realiza una busqueda vectorizada de combinaciones.

Utiliza:
- Ventanas de covarianza.
- Ventanas CAGR de 10, 20, 180, 250 y 390 dias.
- Periodos diarios y semanales.
- Limites por activo.
- Factores de utilidad.

El objetivo es evitar la dependencia de una unica ventana de estimacion.
Combina volatilidad, rendimiento acumulado y estabilidad.


4.3 DDN LIMITED PORTFOLIO

ddn_ltd_portfolio.py crea pesos limitados por drawdown.

Medidas principales:
- Drawdown relativo.
- Desviacion de drawdown.
- CAGR diario.
- Limite individual por activo.
- Limite separado para activos arriesgados.
- Limite total de apalancamiento.

Activos arriesgados incluidos:
- BTC-USD.
- CL=F.

Activos excluidos del modelo DDN:
- ES=F.
- EURUSD=X.


4.4 MINMAX MEAN PORTFOLIO

minmax_mean_portfolio.py observa la diferencia entre valores maximos
y medios recientes.

Utiliza:
- minmax_w = 180 dias.
- Un umbral de 3 % sobre la media minima.
- Limites por activo.
- Ponderacion vectorizada.


4.5 COMBINACION DE SISTEMAS

Strategy.py almacena cada fuente en:
- scipy.
- vectorized.
- ddn.
- minmax.

Los factores configurados son:
- scipy_blend_factor.
- vectorized_blend_factor.
- ddn_blend_factor.
- minmax_blend_factor.

Cada fuente se normaliza y combina con las demas.
Luego se aplica comb_weights, que contiene los factores RSI, Euribor,
DDN y correlacion.


5. CREACION DE POSICIONES
-------------------------

Tras combinar los pesos se aplican las restricciones finales.

Aplicadas por Strategy:
- Limite superior por activo.
- Eliminacion de pesos menores de w_min_lim.
- Limites superiores e inferiores.
- Ajuste por CAGR diario.

Aplicadas por Training_Markowitz o Trading_Markowitz:
- Limite de volatilidad aplicado dos veces.
- Exponente de posicion.
- Multiplicador de posicion.
- Exclusion o ajuste de activos concretos.
- Exposicion maxima.
- Numero maximo de contratos.

Formula aproximada:

posicion = sign(peso) * abs(peso) ^ pos_exp_factor
posicion = posicion * pos_mult_factor

Luego se convierte el peso objetivo en numero de contratos.


6. BACKTEST SECUNCIAL
---------------------

Backtest_Class.py es el motor de simulacion.

Entradas:
- Posiciones objetivo.
- Precios Open, High, Low y Close.
- Multiplicador de cada contrato.
- Tipo EUR/USD.
- Euribor.
- Comisiones.
- Margen.
- Limites de exposicion.

Para cada dia:
1. Lee la posicion objetivo.
2. Calcula el numero de contratos.
3. Compara con la posicion anterior.
4. Calcula si es una compra o venta.
5. Calcula el precio de stop.
6. Comprueba si el precio entra en el rango intradia.
7. Ejecuta o cancela la orden.
8. Actualiza posiciones.
9. Calcula rentabilidad del mantenimiento.
10. Calcula rentabilidad de ejecucion.
11. Resta comisiones.
12. Convierte USD a EUR.
13. Añade la rentabilidad del efectivo.

TRIGGERS

La compra exige:
- Que la posicion objetivo este subiendo.
- Que el minimo reciente permita la entrada.

La venta exige:
- Que la posicion objetivo este cayendo.
- Que la maxima reciente permita la salida.

Los precios de stop se calculan con volatilidad historica
y limites de Low/High.

CASH

El efectivo se calcula a partir del Euribor.
Se reserva dinero segun:
- Margen de futuros.
- ETF_TICKERS.
- BTC-USD.
- Margen por activos futuros.

Si el Euribor supera el minimo configurado:
- Se calcula rendimiento sobre el efectivo libre.
- Se agrega a portfolio_value_eur.


7. RESULTADOS Y LOGS
--------------------

El backtest genera:

- bt_log_dict: datos internos por dia.
- log_history: eventos de orden, ejecucion, cancelacion y fin de dia.
- eod_log_history: posiciones y valores al cierre.
- trading_history: dias en los que cambia la cartera.

Archivos generados:
- results/training_log_history.csv
- results/training_eod_log_history.csv
- results/training_positions.csv
- results/trading_log_history.csv

El log incluye:
- Fecha y hora.
- Activo.
- Buy/Sell.
- Tipo Market/Stop.
- Numero de contratos.
- Precio.
- Comision.
- Posicion anterior y posterior.
- Valor de cartera en USD y EUR.
- Ganancia diaria.
- Drawdown.
- Cash en euros.
- Tipo de cambio.


8. APLICACION STREAMLIT
-----------------------

app.py carga la aplicacion web.

La pagina muestra:
- Precios actuales.
- Variacion diaria.
- Posiciones actuales.
- Numero de contratos.
- Exposicion.
- Valor de cartera.
- Rentabilidad diaria, semanal y mensual.
- Drawdown.
- Ordenes del dia.
- Prevision de siguientes operaciones.
- Evolucion por activo.
- Reporte QuantStats.

app.py utiliza:
- Streamlit para la interfaz.
- Altair para graficos.
- QuantStats para analisis.
- Trading_Markowitz.compute para calcular posiciones.
- Market_Data_Feed para datos y cache.

El cache tiene una validez de 900 segundos.
El boton Refresh limpia el cache y vuelve a descargar datos.


9. TRADING ACTUAL
-----------------

Trading_Markowitz.py realiza el trading de datos recientes.

No vuelve a optimizar la estrategia desde cero.
Carga los parametros entrenados y:

1. Descarga datos actuales.
2. Calcula indicadores.
3. Aplica parametros de params_train.csv.
4. Calcula posiciones objetivo.
5. Aplica restricciones finales.
6. Ejecuta el backtest sobre los datos simulados.
7. Obtiene las posiciones a colocar.
8. Genera el orden log.

No hay conexion directa a un broker.
Las ordenes se consideran instrucciones manuales.


10. NOTIFICACIONES TELEGRAM
---------------------------

trading_bot.py obtiene las posiciones y genera un resumen.

El resumen contiene:
- Fecha y hora.
- Ordenes de hoy.
- Ordenes previstas.
- Activos y contratos.
- Exposicion.
- Cash.
- Euribor.
- Valor de cartera.
- Variacion diaria.
- Variacion semanal.
- Variacion mensual.
- Variacion anual.
- URL de Streamlit.

La ejecucion automatizada se define en:

.github/workflows/trading_alert.yml

Caracteristicas:
- Se ejecuta los dias laborables.
- Cron configurado a las 05:00 UTC.
- Equivale a las 06:00 CET o 07:00 CEST segun horario.
- Instala requirements.txt.
- Ejecuta trading_bot.py.
- Usa secretos GitHub:
  TELEGRAM_TOKEN
  TELEGRAM_CHAT_ID


11. SISTEMAS UTILIZADOS
-----------------------

Entrenamiento y datos:
- Pandas y NumPy.
- SciPy para optimizacion.
- Scikit-learn para metricas.
- Yahoo Finance.
- pandas-market-calendars.
- ta para indicadores tecnicos.
- Euribor externo.

Estrategia:
- Markowitz clasico.
- Markowitz vectorizado.
- DDN portfolio.
- MinMax portfolio.
- RSI.
- Euribor.
- Volatilidad.
- CAGR.
- Drawdown.
- Kelly.

Backtest:
- Motor secuencial propio en Backtest_Class.py.
- Mecanica de contratos y margen.
- Conversion USD/EUR.
- Comisiones por activo.
- Euribor sobre efectivo libre.
- Precios de stop.

Interfaz:
- Streamlit.
- Altair.
- Matplotlib.
- QuantStats/QuantStats Lumi.

Integracion:
- GitHub Actions.
- Telegram API.
- Requests.
- GitHub Secrets.


12. DIFERENCIA ENTRE ENTRENAMIENTO Y TRADING
---------------------------------------------

ENTRENAMIENTO

Training_Markowitz.py:
- Usa todo el historial disponible.
- Ejecuta walk-forward.
- Optimiza parametros.
- Guarda CSV con parametros.
- Ejecuta backtest historico.
- Puede calcular reportes complejos.

TRADING

Trading_Markowitz.py:
- Usa datos actuales.
- Carga parametros ya entrenados.
- Aplica el modelo al periodo reciente.
- Calcula posiciones estimadas.
- Genera ordenes previstas.
- No necesita optimizar de nuevo en cada consulta.


13. LIMITACIONES DEL SISTEMA
----------------------------

- Yahoo Finance puede publicar datos incompletos o con retraso.
- El backtest usa OHLC e aproxima ejecuciones.
- Las condiciones de broker reales pueden ser diferentes.
- No se contempla slippage detallado.
- Las comisiones son fijas por contrato.
- Las posiciones se ejecutan manualmente.
- Los futuros pueden tener ajustes de contrato y margen distintos.
- El cash y los futuros deben conservarse sincronizados.
- Un sistema de modelo puede tener overfitting.
- La salida no constituye asesoramiento financiero.

