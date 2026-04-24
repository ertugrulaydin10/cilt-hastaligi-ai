import React, { useState } from 'react';
import { StyleSheet, Text, View, TouchableOpacity, Image, ActivityIndicator, ScrollView, Alert } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { Ionicons } from '@expo/vector-icons';
import axios from 'axios';

export default function App() {
  const [image, setImage] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  // API IP adresi - Bilgisayarının Wi-Fi IPv4 adresini buraya girmelisin.
  const [serverIp, setServerIp] = useState('192.168.1.166');

  const pickImage = async () => {
    let permissionResult = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (permissionResult.granted === false) {
      Alert.alert("İzin Gerekli", "Galerinize erişmek için izin vermelisiniz.");
      return;
    }

    let result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      allowsEditing: true,
      aspect: [4, 4],
      quality: 1,
    });

    if (!result.canceled) {
      setImage(result.assets[0].uri);
      setResult(null); // Yeni resim seçildiğinde eski sonucu temizle
      setError(null);
    }
  };

  const takePhoto = async () => {
    let permissionResult = await ImagePicker.requestCameraPermissionsAsync();
    if (permissionResult.granted === false) {
      Alert.alert("İzin Gerekli", "Kameranıza erişmek için izin vermelisiniz.");
      return;
    }

    let result = await ImagePicker.launchCameraAsync({
      allowsEditing: true,
      aspect: [4, 4],
      quality: 1,
    });

    if (!result.canceled) {
      setImage(result.assets[0].uri);
      setResult(null);
      setError(null);
    }
  };

  const analyzeImage = async () => {
    if (!image) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', {
      uri: image,
      name: 'photo.jpg',
      type: 'image/jpeg',
    });

    try {
      const url = `http://${serverIp}:8000/predict`;
      console.log('İstek gönderiliyor:', url);
      const response = await axios.post(url, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 60000, // CPU inference yavaş olabilir, 60 saniye bekle
      });

      setResult(response.data);
    } catch (err) {
      console.error('Hata detayı:', err.message, err.code);
      if (err.code === 'ECONNABORTED') {
        setError(`Sunucu ${serverIp}:8000 adresinden 60 saniye içinde yanıt vermedi. Model CPU üzerinde çalışıyorsa bu normal olabilir. Tekrar deneyin.`);
      } else if (err.message === 'Network Error') {
        setError(`Sunucuya (${serverIp}:8000) bağlanılamadı. Kontrol edin:\n• Backend çalışıyor mu? (python main.py)\n• Telefon ve PC aynı WiFi'da mı?\n• IP adresi doğru mu?\n• Windows Firewall 8000 portunu engelliyor olabilir.`);
      } else {
        setError(`Hata oluştu: ${err.message}`);
      }
    } finally {
      setLoading(false);
    }
  };

  const getClassName = (code) => {
    const classMap = {
      'ACK': 'Aktinik Keratoz (Öncül Lezyon)',
      'BCC': 'Bazal Hücreli Karsinom',
      'NEV': 'Nevüs (Normal Ben)',
      'SEK': 'Seboreik Keratoz (İyi Huylu)'
    };
    return classMap[code] || code;
  };

  return (
    <ScrollView style={styles.container} contentContainerStyle={{ flexGrow: 1 }}>
      <View style={styles.header}>
        <Text style={styles.headerTitle}>Cilt Sağlığı Ön Değerlendirme</Text>
        <Text style={styles.headerSubtitle}>Yapay Zeka Destekli Analiz</Text>
      </View>

      <View style={styles.tipsContainer}>
        <Ionicons name="information-circle" size={24} color="#2980B9" />
        <View style={{ flex: 1, marginLeft: 10 }}>
          <Text style={{ fontWeight: 'bold', color: '#2471A3', marginBottom: 5 }}>Daha Doğru Analiz İçin:</Text>
          <Text style={styles.tipsText}>• Lütfen lezyonu merkeze alarak çekin.</Text>
          <Text style={styles.tipsText}>• İyi aydınlatılmış ortam tercih edin.</Text>
          <Text style={styles.tipsText}>• Bulanık fotoğraflar analiz kalitesini düşürür.</Text>
        </View>
      </View>

      <View style={styles.content}>
        {/* Görsel Önizleme Alanı */}
        <View style={styles.imageContainer}>
          {image ? (
            <Image source={{ uri: image }} style={styles.image} />
          ) : (
            <View style={styles.placeholder}>
              <Ionicons name="image-outline" size={60} color="#CBD5E1" />
              <Text style={styles.placeholderText}>Analiz etmek için bir fotoğraf seçin</Text>
            </View>
          )}
        </View>

        {/* Butonlar */}
        <View style={styles.buttonRow}>
          <TouchableOpacity style={styles.iconButton} onPress={takePhoto}>
            <Ionicons name="camera" size={24} color="#FFF" />
            <Text style={styles.buttonText}>Kamera</Text>
          </TouchableOpacity>
          <TouchableOpacity style={styles.iconButton} onPress={pickImage}>
            <Ionicons name="images" size={24} color="#FFF" />
            <Text style={styles.buttonText}>Galeri</Text>
          </TouchableOpacity>
        </View>

        {image && !loading && !result && (
          <TouchableOpacity style={styles.analyzeButton} onPress={analyzeImage}>
            <Text style={styles.analyzeButtonText}>Analiz Et</Text>
            <Ionicons name="analytics" size={24} color="#FFF" />
          </TouchableOpacity>
        )}

        {loading && (
          <View style={styles.loadingContainer}>
            <ActivityIndicator size="large" color="#3498DB" />
            <Text style={styles.loadingText}>Görüntü İşleniyor, Lütfen Bekleyin...</Text>
          </View>
        )}

        {error && (
          <View style={styles.errorContainer}>
            <Ionicons name="alert-circle" size={24} color="#E74C3C" />
            <Text style={styles.errorText}>{error}</Text>
          </View>
        )}

        {/* Sonuç Ekranı */}
        {result && (
          <View style={styles.resultContainer}>
            {result.is_reliable ? (
              <>
                <View style={styles.mainResultBox}>
                  <Text style={styles.resultLabel}>Öngörülen Sınıf</Text>
                  <Text style={styles.predictedClass}>{getClassName(result.predicted_class)}</Text>
                  <Text style={styles.confidence}>Güven Skoru: %{(result.confidence * 100).toFixed(1)}</Text>
                </View>

                <View style={styles.topPredictionsContainer}>
                  <Text style={styles.topPredictionsTitle}>Tüm Olasılıklar (Top-N)</Text>
                  {result.top_predictions.map((pred, index) => (
                    <View key={index} style={styles.predictionRow}>
                      <Text style={styles.predictionClassName}>{getClassName(pred.class)}</Text>
                      <View style={styles.progressBarContainer}>
                        <View style={[styles.progressBarFill, { width: `${pred.score * 100}%` }]} />
                      </View>
                      <Text style={styles.predictionScore}>%{(pred.score * 100).toFixed(1)}</Text>
                    </View>
                  ))}
                </View>

                <View style={styles.disclaimerContainer}>
                  <Ionicons name="medical" size={24} color="#E67E22" />
                  <Text style={styles.disclaimerText}>
                    {result.medical_disclaimer} Bu sonuç yalnızca ön değerlendirme amaçlıdır. Kesin tanı için dermatoloji uzmanına başvurun.
                  </Text>
                </View>
              </>
            ) : (
              <View style={styles.unreliableContainer}>
                <Ionicons name="warning" size={48} color="#E74C3C" style={{ marginBottom: 10 }} />
                <Text style={styles.unreliableTitle}>Sonuç Güvenilir Değil</Text>
                <Text style={styles.unreliableDesc}>
                  {result.medical_disclaimer}
                </Text>
                <TouchableOpacity style={styles.retryButton} onPress={() => setResult(null)}>
                  <Text style={styles.retryButtonText}>Yeni Fotoğraf Seç</Text>
                </TouchableOpacity>
              </View>
            )}
          </View>
        )}
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: '#F8FAFC',
  },
  header: {
    backgroundColor: '#2C3E50',
    paddingTop: 60,
    paddingBottom: 20,
    paddingHorizontal: 20,
    borderBottomLeftRadius: 20,
    borderBottomRightRadius: 20,
    elevation: 5,
  },
  headerTitle: {
    color: '#FFF',
    fontSize: 24,
    fontWeight: 'bold',
  },
  headerSubtitle: {
    color: '#BDC3C7',
    fontSize: 14,
    marginTop: 5,
  },
  content: {
    padding: 20,
    alignItems: 'center',
  },
  tipsContainer: {
    flexDirection: 'row',
    backgroundColor: '#EBF5FB',
    padding: 15,
    marginHorizontal: 20,
    marginTop: 15,
    borderRadius: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#AED6F1',
  },
  tipsText: {
    flex: 1,
    marginLeft: 10,
    color: '#2471A3',
    fontSize: 13,
    lineHeight: 18,
  },
  imageContainer: {
    width: '100%',
    height: 300,
    backgroundColor: '#FFF',
    borderRadius: 15,
    overflow: 'hidden',
    justifyContent: 'center',
    alignItems: 'center',
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 5,
    elevation: 3,
    marginBottom: 20,
  },
  image: {
    width: '100%',
    height: '100%',
    resizeMode: 'cover',
  },
  placeholder: {
    alignItems: 'center',
    justifyContent: 'center',
  },
  placeholderText: {
    marginTop: 10,
    color: '#94A3B8',
    fontSize: 16,
  },
  buttonRow: {
    flexDirection: 'row',
    justifyContent: 'space-between',
    width: '100%',
    marginBottom: 20,
  },
  iconButton: {
    flexDirection: 'row',
    backgroundColor: '#34495E',
    paddingVertical: 12,
    paddingHorizontal: 20,
    borderRadius: 10,
    alignItems: 'center',
    justifyContent: 'center',
    width: '48%',
  },
  buttonText: {
    color: '#FFF',
    marginLeft: 8,
    fontSize: 16,
    fontWeight: '600',
  },
  analyzeButton: {
    flexDirection: 'row',
    backgroundColor: '#27AE60',
    paddingVertical: 15,
    paddingHorizontal: 30,
    borderRadius: 30,
    alignItems: 'center',
    justifyContent: 'center',
    width: '100%',
    elevation: 3,
    marginBottom: 20,
  },
  analyzeButtonText: {
    color: '#FFF',
    fontSize: 18,
    fontWeight: 'bold',
    marginRight: 10,
  },
  loadingContainer: {
    alignItems: 'center',
    marginVertical: 20,
  },
  loadingText: {
    marginTop: 10,
    color: '#34495E',
    fontSize: 16,
  },
  errorContainer: {
    flexDirection: 'row',
    backgroundColor: '#FDEDEC',
    padding: 15,
    borderRadius: 10,
    alignItems: 'center',
    width: '100%',
    marginBottom: 20,
    borderWidth: 1,
    borderColor: '#F5B7B1',
  },
  errorText: {
    color: '#C0392B',
    marginLeft: 10,
    flex: 1,
    fontSize: 14,
  },
  resultContainer: {
    width: '100%',
  },
  mainResultBox: {
    backgroundColor: '#FFF',
    padding: 20,
    borderRadius: 15,
    alignItems: 'center',
    marginBottom: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 2 },
    shadowOpacity: 0.1,
    shadowRadius: 5,
    elevation: 3,
    borderLeftWidth: 5,
    borderColor: '#3498DB',
  },
  resultLabel: {
    fontSize: 14,
    color: '#7F8C8D',
    marginBottom: 5,
  },
  predictedClass: {
    fontSize: 22,
    fontWeight: 'bold',
    color: '#2C3E50',
    marginBottom: 5,
    textAlign: 'center',
  },
  confidence: {
    fontSize: 16,
    color: '#27AE60',
    fontWeight: '600',
  },
  topPredictionsContainer: {
    backgroundColor: '#FFF',
    padding: 15,
    borderRadius: 15,
    marginBottom: 20,
    shadowColor: '#000',
    shadowOffset: { width: 0, height: 1 },
    shadowOpacity: 0.05,
    shadowRadius: 3,
    elevation: 2,
  },
  topPredictionsTitle: {
    fontSize: 16,
    fontWeight: 'bold',
    color: '#34495E',
    marginBottom: 15,
  },
  predictionRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 12,
  },
  predictionClassName: {
    width: '35%',
    fontSize: 13,
    color: '#2C3E50',
    fontWeight: '500',
  },
  progressBarContainer: {
    flex: 1,
    height: 8,
    backgroundColor: '#ECF0F1',
    borderRadius: 4,
    marginHorizontal: 10,
    overflow: 'hidden',
  },
  progressBarFill: {
    height: '100%',
    backgroundColor: '#3498DB',
  },
  predictionScore: {
    width: '15%',
    fontSize: 13,
    color: '#7F8C8D',
    textAlign: 'right',
  },
  disclaimerContainer: {
    flexDirection: 'row',
    backgroundColor: '#FEF9E7',
    padding: 15,
    borderRadius: 10,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#FAD7A1',
  },
  disclaimerText: {
    flex: 1,
    marginLeft: 10,
    color: '#D35400',
    fontSize: 14,
    lineHeight: 20,
    fontWeight: '500',
  },
  unreliableContainer: {
    backgroundColor: '#FDEDEC',
    padding: 20,
    borderRadius: 15,
    alignItems: 'center',
    borderWidth: 1,
    borderColor: '#F5B7B1',
  },
  unreliableTitle: {
    fontSize: 20,
    fontWeight: 'bold',
    color: '#C0392B',
    marginBottom: 10,
  },
  unreliableDesc: {
    fontSize: 14,
    color: '#E74C3C',
    textAlign: 'center',
    marginBottom: 20,
    lineHeight: 20,
  },
  retryButton: {
    backgroundColor: '#C0392B',
    paddingVertical: 12,
    paddingHorizontal: 30,
    borderRadius: 25,
  },
  retryButtonText: {
    color: '#FFF',
    fontSize: 16,
    fontWeight: 'bold',
  }
});
