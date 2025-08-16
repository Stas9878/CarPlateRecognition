import os
import cv2
import json
from datetime import datetime


def detect_plates(video_path):
    '''Основная функция для обнаружения номеров на видео'''

    # Создаем папку для результатов
    if not os.path.exists('plates'):
        os.makedirs('plates')
    
    # Открываем видео
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print('Ошибка: Не удалось открыть видео')
        return
    
    results = {}
    frame_count = 0
    
    print('🎬 Начинаю обработку видео...')
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        
        # Каждый 30-й кадр (примерно 1 раз в секунду при 30 FPS)
        if frame_count % 30 == 0:
            # Ищем контуры (потенциальные номера)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 1000:  # Фильтруем по размеру
                    x, y, w, h = cv2.boundingRect(contour)
                    
                    # Проверяем пропорции (номер шире, чем выше)
                    if 2 < w/h < 5:
                        # Сохраняем изображение номера
                        plate_img = frame[y:y+h, x:x+w]
                        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                        filename = f'plates/plate_{timestamp}_{frame_count}.jpg'
                        cv2.imwrite(filename, plate_img)
                        
                        # Добавляем в результаты
                        plate_id = f'plate_{timestamp}_{frame_count}'
                        results[plate_id] = {
                            'номер': 'A123BC77',  # Заглушка
                            'время_кадр': frame_count,
                            'время_реальное': datetime.now().strftime('%H:%M:%S'),
                            'файл': filename,
                            'координаты': [x, y, w, h]
                        }
                        
                        print(f'🚗 Обнаружен номер в кадре {frame_count}')
                        
                        # Рисуем рамку
                        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Показываем прогресс каждые 100 кадров
        if frame_count % 100 == 0:
            print(f'📊 Обработано кадров: {frame_count}')
    
    cap.release()
    
    # Сохраняем результаты
    with open('результаты.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f'\n✅ Готово! Обработано {frame_count} кадров')
    print(f'📁 Найдено номеров: {len(results)}')
    print(f'💾 Результаты сохранены в \'результаты.json\'')
    print(f'🖼️  Изображения в папке \'plates/\'')
    
    return results


def main():
    print('🚗 Система распознавания номеров')
    print('=' * 40)
    
    # Запрашиваем путь к видео
    video_path = input('Введите путь к видео: ').strip()
    
    if not os.path.exists(video_path):
        print('❌ Файл не найден!')
        return
    
    try:
        detect_plates(video_path)
    except KeyboardInterrupt:
        print('\n⏹️  Обработка прервана')
    except Exception as e:
        print(f'❌ Ошибка: {e}')


if __name__ == "__main__":
    main()
