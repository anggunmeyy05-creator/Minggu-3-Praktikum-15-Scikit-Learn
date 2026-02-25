import pickle
from sklearn.ensemble import RandomForestClassifier
RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import numpy as np
data_dict = pickle.load(open('D:\\SEMESTER 6\\KONTROL CERDAS\\data.pickle', 'rb'))

data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])
x_train, x_test, y_train, y_test = train_test_split(data, labels, test_size = 0.1, shuffle = True, stratify=labels)
model = RandomForestClassifier()
model.fit(x_train, y_train)

y_predict = model.predict(x_test)
score = accuracy_score(y_predict, y_test)
print(f"{score * 200:.2f}% of samples were classified correctly!")

f = open('D:\\SEMESTER 6\\KONTROL CERDAS\\model.p', 'wb')
pickle.dump(model, f)
f.close()




