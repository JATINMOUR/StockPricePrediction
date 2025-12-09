import re
from django.shortcuts import render,HttpResponse
import yfinance as yf
import math
from sklearn.preprocessing import MinMaxScaler
# Create your views here.
import numpy as np
import tensorflow as tf
import keras
from keras.preprocessing import image
from keras.models import Sequential
from keras.layers import Conv2D, MaxPool2D, Flatten,Dense,Dropout,BatchNormalization,LSTM,Bidirectional
from keras import regularizers
from tensorflow.keras.optimizers import Adam,RMSprop,SGD,Adamax
import csv
from keras.callbacks import EarlyStopping,ModelCheckpoint
from keras import optimizers
import pandas as pd
from datetime import timedelta, date
from django.core.paginator import Paginator
import pandas as pd
import yfinance as yf
from datetime import date, timedelta
from django.core.paginator import Paginator
from django.shortcuts import render


df=None
df1=None
df2=None
import requests  # Add this import

NEWS_API_KEY = '0bbb7ed4b1864ad2bf7f03b3d6cbec32'  # Replace with your NewsAPI key

def home(request):
    global df
    context = {"flag": False}
    if request.method == 'POST':
        stocks = str(request.POST.get('company1'))
        start_date = str(request.POST.get('start_date'))
        close_date = str(request.POST.get('close_date'))

        bitcoin = yf.Ticker(stocks)
        des = bitcoin.info
        temp_des = {}
        for key in des:
            if des[key] != 'None' and des[key] != []:
                temp_des[key] = des[key]
        des = temp_des

        df = bitcoin.history(start=str(start_date), end=str(close_date), actions=False)

        # Fetch news articles using NewsAPI
        try:
            company_name = des.get('shortName', stocks)  # Use company name or stock symbol
            news_url = f"https://newsapi.org/v2/everything?q={company_name}&apiKey={NEWS_API_KEY}"
            response = requests.get(news_url)
            response.raise_for_status()  # Raise an error for bad responses
            news_data = response.json()

            # Extract relevant news articles
            if news_data.get('articles'):
                news = [
                    {"title": article['title'], "link": article['url']}
                    for article in news_data['articles'][:5]  # Limit to 5 articles
                ]
            else:
                news = [{"title": "No news available", "link": "#"}]
        except Exception as e:
            print(f"Error fetching news: {e}")
            news = [{"title": "Error fetching news", "link": "#"}]

        df['Date'] = df.index.strftime('%d-%m-%Y')
        x = list(map(str, df.index.strftime('%d-%m-%y')))

        y_high = list(df['High'])
        y_open = list(df['Open'])
        y_low = list(df['Low'])
        y_close = list(df['Close'])
        y_volume = list(df['Volume'])

        context = {
            'x': x,
            'y_high': y_high,
            'y_low': y_low,
            'y_open': y_open,
            'y_close': y_close,
            'y_volume': y_volume,
            'company': stocks,
            'df': df,
            'predicted_x': [1, 2, 3, 4, 5],
            'predicted_y': [5, 4, 3, 2, 1],
            'max_price': round(max(y_high), 2),
            'min_price': round(min(y_low), 2),
            'last_day_price': round(y_close[-1], 2),
            'change_in_price': round(y_high[-1] - y_high[0], 2),
            'change_in_precentage': round(((y_high[-1] - y_high[0]) / y_high[0]) * 100, 2),
            "description": des,
            "flag": True,
            'company': stocks,
            'start_date': start_date,
            'close_date': close_date,
            'news': news  # Add news to the context
        }

    return render(request, 'home2.html', context)

def compare(request):
    stocks1 = "BTC-INR"
    stocks2 = "AAPL"
    start_date = '2021-06-19'
    close_date = '2022-08-13'
    context = {
        "flag": False
    }
    if request.method == 'POST':
        stocks1 = request.POST.get('company1')
        stocks2 = request.POST.get('company2')
        start_date = str(request.POST.get('start_date'))
        close_date = str(request.POST.get('close_date'))

        global df1, df2
        data1 = yf.Ticker(stocks1)
        df1 = data1.history(start=str(start_date), end=str(close_date), actions=False)
        df1['Date'] = df1.index.strftime('%d-%m-%y')

        x_stock1 = list(map(str, df1.index.strftime('%d-%m-%y')))
        y_high_stock1 = list(df1['High'])
        y_open_stock1 = list(df1['Open'])
        y_low_stock1 = list(df1['Low'])
        y_close_stock1 = list(df1['Close'])
        y_volume_stock1 = list(df1['Volume'])

        data2 = yf.Ticker(stocks2)
        df2 = data2.history(start=str(start_date), end=str(close_date), actions=False)
        df2['Date'] = df2.index.strftime('%d-%m-%y')

        x_stock2 = list(map(str, df2.index.strftime('%d-%m-%y')))
        y_high_stock2 = list(df2['High'])
        y_open_stock2 = list(df2['Open'])
        y_low_stock2 = list(df2['Low'])
        y_close_stock2 = list(df2['Close'])
        y_volume_stock2 = list(df2['Volume'])

        x_final = x_stock2[:]
        if len(x_stock2) < len(x_stock1):
            y_high_stock2 = y_high_stock2[-len(x_stock2):]
            y_open_stock2 = y_open_stock2[-len(x_stock2):]
            y_low_stock2 = y_low_stock2[-len(x_stock2):]
            y_close_stock2 = y_close_stock2[-len(x_stock2):]
            y_volume_stock2 = y_volume_stock2[-len(x_stock2):]
            x_final = x_stock2[:]
        elif len(x_stock2) > len(x_stock1):
            y_high_stock1 = y_high_stock1[-len(x_stock1):]
            y_open_stock1 = y_open_stock1[-len(x_stock1):]
            y_low_stock1 = y_low_stock1[-len(x_stock1):]
            y_close_stock1 = y_close_stock1[-len(x_stock1):]
            y_volume_stock1 = y_volume_stock1[-len(x_stock1):]
            x_final = x_stock1[:]

        # Fetch news for both stocks
        try:
            # News for stock 1
            company_name1 = data1.info.get('shortName', stocks1)
            news_url1 = f"https://newsapi.org/v2/everything?q={company_name1}&apiKey={NEWS_API_KEY}"
            response1 = requests.get(news_url1)
            response1.raise_for_status()
            news_data1 = response1.json()
            news1 = [
                {"title": article['title'], "link": article['url']}
                for article in news_data1.get('articles', [])[:5]
            ] if news_data1.get('articles') else [{"title": "No news available", "link": "#"}]

            # News for stock 2
            company_name2 = data2.info.get('shortName', stocks2)
            news_url2 = f"https://newsapi.org/v2/everything?q={company_name2}&apiKey={NEWS_API_KEY}"
            response2 = requests.get(news_url2)
            response2.raise_for_status()
            news_data2 = response2.json()
            news2 = [
                {"title": article['title'], "link": article['url']}
                for article in news_data2.get('articles', [])[:5]
            ] if news_data2.get('articles') else [{"title": "No news available", "link": "#"}]
        except Exception as e:
            print(f"Error fetching news: {e}")
            news1 = [{"title": "Error fetching news for stock 1", "link": "#"}]
            news2 = [{"title": "Error fetching news for stock 2", "link": "#"}]

        context = {
            'x': x_final,
            'y_high_stock1': y_high_stock1,
            'y_open_stock1': y_open_stock1,
            'y_low_stock1': y_low_stock1,
            'y_close_stock1': y_close_stock1,
            'y_high_stock2': y_high_stock2,
            'y_open_stock2': y_open_stock2,
            'y_low_stock2': y_low_stock2,
            'y_close_stock2': y_close_stock2,
            'y_volume_stock1': y_volume_stock1,
            'y_volume_stock2': y_volume_stock2,
            'company1': stocks1,
            'company2': stocks2,
            'df1': df1,
            'df2': df2,
            'max_price_stock1': round(max(y_high_stock1), 2),
            'min_price_stock1': round(min(y_low_stock1), 2),
            'last_day_price_stock1': round(y_close_stock1[-1], 2),
            'change_in_price_stock1': round(y_high_stock1[-1] - y_high_stock1[0], 2),
            'change_in_precentage_stock1': round(((y_high_stock1[-1] - y_high_stock1[0]) / y_high_stock1[0]) * 100, 2),
            'max_price_stock2': round(max(y_high_stock2), 2),
            'min_price_stock2': round(min(y_low_stock2), 2),
            'last_day_price_stock2': round(y_close_stock2[-1], 2),
            'change_in_price_stock2': round(y_high_stock2[-1] - y_high_stock2[0], 2),
            'change_in_precentage_stock2': round(((y_high_stock2[-1] - y_high_stock2[0]) / y_high_stock2[0]) * 100, 2),
            'flag': True,
            "start_date": start_date,
            "close_date": close_date,
            "news1": news1,  # Add news for stock 1
            "news2": news2   # Add news for stock 2
        }
    return render(request, 'compare2.html', context)


def download(request,id):
    global df,df1,df2
    response = HttpResponse(content_type='text/csv')
    response['Content-Disposition'] = 'attachment; filename="data.csv"' # your filename
    
    if id=='0':
        writer = csv.writer(response)
        writer.writerow(['Date', 'Open', 'High', 'Low', 'Close', 'Volume'])
        for ind in df.index:
            writer.writerow([ind,df['Open'][ind],df['High'][ind],df['Low'][ind],df['Close'][ind],df['Volume'][ind]])
    elif id=='1':
        writer = csv.writer(response)
        writer.writerow(['Date', 'Open', 'High', 'Low', 'Close', 'Volume'])
        for ind in df1.index:
            writer.writerow([ind,df1['Open'][ind],df1['High'][ind],df1['Low'][ind],df1['Close'][ind],df1['Volume'][ind]])
    elif id=='2':
        writer = csv.writer(response)
        writer.writerow(['Date', 'Open', 'High', 'Low', 'Close', 'Volume'])
        for ind in df2.index:
            writer.writerow([ind,df2['Open'][ind],df2['High'][ind],df2['Low'][ind],df2['Close'][ind],df2['Volume'][ind]])
    elif id=='3':
        writer = csv.writer(response)
        writer.writerow(['', 'Date','Prediction'])
        for ind in df.index:
            writer.writerow([ind,df['Date'][ind],df['Prediction'][ind]])
    elif id=='4':
        writer = csv.writer(response)
        writer.writerow(['', 'Symbol','Name','High','Low','Open','Close','Net Change','% Change','Industory','Country'])
        for ind in df.index:
            writer.writerow([ind,df['symbol'][ind],df['name'][ind],df['high'][ind],df['low'][ind],df['open'][ind],df['close'][ind],df['net change'][ind],df['% Change'][ind],df['industory'][ind],df['country'][ind]])
    return response




def predict(request):
    global df
    stocks = "BTC-INR"
    start_date = '2000-04-01'
    close_date = '2022-08-13'
    context = {"flag": False}
    
    if request.method == 'POST':
        stocks = request.POST.get('company1')
        days = int(request.POST.get('days'))
        bitcoin = yf.Ticker(stocks)
        df = bitcoin.history(start=str(start_date), end=str(close_date), actions=False)
       
        x = list(map(str, df.index.strftime('%d-%m-%y')))
        y_high = list(df['Close'])
        df = df.drop(['Open', 'High', 'Volume', 'Low'], axis=1)
        min_max_scalar = MinMaxScaler(feature_range=(0, 1))
        data = df.values
        scaled_data = min_max_scalar.fit_transform(data)
        train_data = scaled_data[:, :]
        x_train = []
        y_train = []
        interval = 90
        for i in range(interval, len(train_data)):
            x_train.append(train_data[i-interval:i, 0])
            y_train.append(train_data[i, 0])
        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))
        
        stop = EarlyStopping(
            monitor='val_loss', 
            mode='min',
            patience=5
        )

        checkpoint = ModelCheckpoint(
            filepath='./model.weights.h5',
            save_weights_only=True,
            monitor='val_loss',
            mode='min',
            save_best_only=True
        )

        model = Sequential()
        model.add(LSTM(200, return_sequences=True, input_shape=(x_train.shape[1], 1)))
        model.add(LSTM(units=100))
        model.add(Dense(100))
        model.add(Dense(1))

        adam = optimizers.Adam(learning_rate=0.0005)

        model.compile(optimizer=adam, loss='mse')
        model.fit(x_train, y_train, batch_size=512, epochs=10, shuffle=True, validation_split=0.05, callbacks=[checkpoint, stop])
        model.load_weights("./model.weights.h5")

        df_test = bitcoin.history(start='2000-01-01', end='2032-05-13', actions=False)
        df_test = df_test.drop(['Open', 'High', 'Volume', 'Low'], axis=1)
        predicted = []
        for i in range(days):
            if predicted != []:
                if (-interval + i) < 0:
                    test_value = df_test[-interval + i:].values
                    test_value = np.append(test_value, predicted)
                else:
                    test_value = np.array(predicted)
            else:
                test_value = df_test[-interval + i:].values
            test_value = test_value[-interval:].reshape(-1, 1)
            test_value = min_max_scalar.transform(test_value)
            test = []
            test.append(test_value)
            test = np.array(test)
            test = np.reshape(test, (test.shape[0], test.shape[1], 1))
            tomorrow_prediction = model.predict(test)
            tomorrow_prediction = min_max_scalar.inverse_transform(tomorrow_prediction)
            predicted.append(tomorrow_prediction[0][0])
        predicted_x = []
        for i in range(1, days + 1):
            predicted_x.append(str((date.today() + timedelta(days=i)).strftime('%d-%m-%y')))
        if predicted[0] < predicted[-1] and y_high[-1] < predicted[-1]:
            buy = "Yes"
        else:
            buy = "No"

        dic = {}
        dic['Date'] = predicted_x
        dic['Prediction'] = predicted
        df = pd.DataFrame.from_dict(dic)

        # Fetch news articles using NewsAPI
        try:
            company_name = bitcoin.info.get('shortName', stocks)  # Use company name or stock symbol
            news_url = f"https://newsapi.org/v2/everything?q={company_name}&apiKey={NEWS_API_KEY}"
            response = requests.get(news_url)
            response.raise_for_status()  # Raise an error for bad responses
            news_data = response.json()

            # Extract relevant news articles
            if news_data.get('articles'):
                news = [
                    {"title": article['title'], "link": article['url']}
                    for article in news_data['articles'][:5]  # Limit to 5 articles
                ]
            else:
                news = [{"title": "No news available", "link": "#"}]
        except Exception as e:
            print(f"Error fetching news: {e}")
            news = [{"title": "Error fetching news", "link": "#"}]

        context = {
            'x': x,
            'y_high': y_high,
            'company': stocks,
            'predicted_x': predicted_x,
            'predicted_y': predicted,
            "flag": True,
            "days": days,
            "csv": zip(predicted_x, predicted),
            "max_price": round(max(predicted), 2),
            "min_price": round(min(predicted), 2),
            "buy": buy,
            "change_in_precentage": round(((max(predicted) - min(predicted)) / (min(predicted))) * 100, 2),
            "change_in_price": round((max(predicted) - min(predicted)), 2),
            "news": news  # Add news to the context
        }
    
    return render(request, 'predict.html', context)


# Load CSV once globally (optional)
ALL_STOCKS_PATH = "C:\\Users\\jatee\\Videos\\StockPricePrediction\\all_stocks.csv"
all_data = pd.read_csv(ALL_STOCKS_PATH)
all_data.set_index('Symbol', inplace=True)

# Helper function to fetch stock data
def fetch_stock_data(symbols, start_date, end_date):
    dic = {'symbol': [], 'name': [], 'high': [], 'low': [], 'open': [], 'close': [],
           'volume': [], 'country': [], 'net change': [], '% Change': [], 'industry': []}
    
    for symbol in symbols:
        try:
            bitcoin = yf.Ticker(symbol)
            df = bitcoin.history(start=start_date, end=end_date, actions=False)
            if len(df) < 2:
                continue
            dic['symbol'].append(symbol)
            dic['name'].append(all_data.loc[symbol, 'Name'])
            dic['high'].append(round(df['High'][-1], 2))
            dic['low'].append(round(df['Low'][-1], 2))
            dic['open'].append(round(df['Open'][-1], 2))
            dic['close'].append(round(df['Close'][-1], 2))
            dic['volume'].append(round(df['Volume'][-1], 2))
            dic['country'].append(all_data.loc[symbol, 'Country'])
            dic['industry'].append(all_data.loc[symbol, 'Industry'])
            dic['net change'].append(round((df['Open'][-1] - df['Open'][-2]), 2))
            dic['% Change'].append(round((df['Open'][-1] - df['Open'][-2]) * 100 / df['Open'][-2], 2))
        except Exception as e:
            print(f"Error fetching data for {symbol}: {e}")
    
    return pd.DataFrame.from_dict(dic)

# Main view
def all_stocks(request):
    today = date.today()
    start_date = (today - timedelta(days=3)).strftime("%Y-%m-%d")
    end_date = today.strftime("%Y-%m-%d")

    if request.method == 'POST':
        search = request.POST.get('search')
        df = fetch_stock_data([search], start_date, end_date)
        context = {"df": df, "flag": False}
        return render(request, 'all_stocks.html', context)

    # Pagination
    one_page = 10
    paginator = Paginator(all_data.reset_index(), one_page)
    page_number = request.GET.get('page')
    page_obj = paginator.get_page(page_number)
    page_symbols = page_obj.object_list['Symbol'].tolist()

    # Fetch paginated stock data
    df = fetch_stock_data(page_symbols, start_date, end_date)

    context = {"df": df, 'page_obj': page_obj, "flag": True}
    return render(request, 'all_stocks.html', context)


def details(request, id):
    global df
    stocks = str(id)

    # Fetch stock data using yfinance
    bitcoin = yf.Ticker(stocks)
    des = bitcoin.info
    temp_des = {}
    for key in des:
        if des[key] != 'None' and des[key] != []:
            temp_des[key] = des[key]
    des = temp_des

    # Fetch historical data
    df = bitcoin.history(start='2000-01-01', end='2032-05-13', actions=False)
    df['Date'] = df.index.strftime('%d-%m-%Y')
    x = list(map(str, df.index.strftime('%d-%m-%y')))
    y_high = list(df['High'])
    y_open = list(df['Open'])
    y_low = list(df['Low'])
    y_close = list(df['Close'])
    y_volume = list(df['Volume'])

    # Fetch news articles related to the stock
    news = bitcoin.news  # Fetch news articles related to the stock

    # Prepare context for rendering
    context = {
        'x': x,
        'y_high': y_high,
        'y_low': y_low,
        'y_open': y_open,
        'y_close': y_close,
        'y_volume': y_volume,
        'company': stocks,
        'df': df,
        'predicted_x': [1, 2, 3, 4, 5],
        'predicted_y': [5, 4, 3, 2, 1],
        'max_price': round(max(y_high), 2),
        'min_price': round(min(y_low), 2),
        'last_day_price': round(y_close[-1], 2),
        'change_in_price': round(y_high[-1] - y_high[0], 2),
        'change_in_precentage': round(((y_high[-1] - y_high[0]) / y_high[0]) * 100, 2),
        "description": des,
        "flag": True,
        'company': stocks,
        'news': news  # Add news to the context
    }

    return render(request, 'details.html', context)