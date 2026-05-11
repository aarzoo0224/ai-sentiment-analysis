from rest_framework.decorators import api_view
from rest_framework.response import Response
from .bert_model import bert_predict

@api_view(['POST'])
def sentiment_api(request):
    text = request.data.get("text")

    sentiment, score = bert_predict(text)

    return Response({
        "text": text,
        "sentiment": sentiment,
        "confidence": score
    })