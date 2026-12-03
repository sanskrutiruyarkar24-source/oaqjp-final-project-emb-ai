"""Emotion detection using the Watson NLP library."""
import json
import requests


def emotion_detector(text_to_analyze):
    """Return the emotion scores and dominant emotion for the given text."""
    url = ('https://sn-watson-emotion.labs.skills.network/v1/'
           'watson.runtime.nlp.v1/NlpService/EmotionPredict')
    headers = {"grpc-metadata-mm-model-id": "emotion_aggregated-workflow_lang_en_stock"}
    input_json = {"raw_document": {"text": text_to_analyze}}
    response = requests.post(url, json=input_json, headers=headers, timeout=10)
    emotions = json.loads(response.text)['emotionPredictions'][0]['emotion']
    result = {name: emotions[name]
              for name in ('anger', 'disgust', 'fear', 'joy', 'sadness')}
    result['dominant_emotion'] = max(result, key=result.get)
    return result
