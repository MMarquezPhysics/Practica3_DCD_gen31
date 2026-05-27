import functions_framework
from datetime import datetime
from pandas import DataFrame
from utils import cluster_to_name, extract_embeddings, load_models, preprocessing, load_misc, sentiment_dict

sentiment_model, cluster_model = load_models()
palabras_comunes, tokenizer, mapa_lemas, diccionario_clases = load_misc()

@functions_framework.http
def main(request):
    try: # PARSEAMOS EL JSON DE ENTRADA
        request_json = request.get_json(silent=True)
    except Exception as e:
        return {"status": "error", "message": f"Error al parsear el JSON: {str(e)}"}, 400
    try:
        assert request_json
    except AssertionError:
        return {"status": "error", "message": "El cuerpo del JSON está vacío"}, 400
    
    try: # PREPROCESAMOS EL TEXTO DE ENTRADA Y CREAMOS EL DATAFRAME
        df_input = DataFrame([request_json])
    except Exception as e:
        return {"status": "error", "message": f"Error al crear el DataFrame: {str(e)}"}, 500
    
    try:
        x_array = preprocessing(df_input, palabras_comunes, tokenizer, mapa_lemas)
    except Exception as e:
        return {"status": "error", "message": f"Error al preprocesar el texto: {str(e)}"}, 500

    try: # CONVERTIMOS A EMBEDDING
        embedding_text = extract_embeddings(sentiment_model, x_array)
    except Exception as e:
        return {"status": "error", "message": f"Error al convertir a embedding: {str(e)}"}, 500

    try: # HACEMOS LA INFERENCIA CON LOS MODELOS CARGADOS
        prediction_sentiment_array = sentiment_model.predict(x_array)
        prediction_cluster_array = cluster_model.predict(embedding_text)
    except Exception as e:
        return {"status": "error", "message": f"Error al hacer la inferencia: {str(e)}"}, 500
    try:
        sentiment_dict_var = sentiment_dict(diccionario_clases, prediction_sentiment_array[0])
        sentiment = max(sentiment_dict_var, key=sentiment_dict_var.get)
        cluster = int(prediction_cluster_array[0])
        cluster_name = cluster_to_name(cluster)
    except Exception as e:
        return {"status": "error", "message": f"Error al asignar las predicciones: {str(e)}"}, 500
    try:
        timestamp = datetime.now().strftime("%d/%m/%YT%H:%M:%S")
    except Exception as e:
        return {"status": "error", "message": f"Error al obtener el timestamp: {str(e)}"}, 500
    try:
        response_data = {
            "status": "success",
            "data": {
                "timestamp": timestamp,
                "student_name": "Mateo Marquez Arias",
                "proba_positive": round(float(sentiment_dict_var["POSITIVE"]), 3),
                "proba_negative": round(float(sentiment_dict_var["NEGATIVE"]), 3),
                "proba_neutral": round(float(sentiment_dict_var["NEUTRAL"]), 3),
                "proba_mixed": round(float(sentiment_dict_var["MIXED"]), 3),
                "class": sentiment,
                "cluster": cluster_name
            }
        }
        return response_data, 200
    except Exception as e:
        return {"status": "error", "message": f"Error en construcción de respuesta: {str(e)}"}, 500