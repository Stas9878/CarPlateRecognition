import re
from datetime import timedelta
import cv2
import easyocr


class CarPlateRecognition:
    '''Класс для распознавания автомобильных номеров на видео'''

    def __init__(self, video_path, gpu=False):
        '''Инициализация системы распознавания'''
        self.video_path = video_path
        self.gpu = gpu

        # Инициализация OCR
        self.reader = easyocr.Reader(['ru', 'en'], gpu=gpu)

        # Регулярное выражение для российских номеров
        self.plate_pattern = re.compile(r'^[АВЕКМНОРСТУХABEKMHOPCTYX]\d{3}[АВЕКМНОРСТУХABEKMHOPCTYX]{2}\d{2,3}$')

        # Атрибуты для хранения результатов
        self.results = []
        self.seen_plates = set()
        self.frame_count = 0
        self.fps = 0
        self.cap = None

        # Параметры обработки
        self.frame_skip = 3  # Обрабатываем каждый N-й кадр
        self.min_confidence = 0.5  # Минимальная уверенность OCR

    def open_video(self):
        '''Открывает видеофайл и получает его параметры'''
        self.cap = cv2.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            raise ValueError('Не удалось открыть видеофайл')

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f'FPS: {self.fps}')
        return True

    def is_valid_plate(self, text):
        '''Проверяет, соответствует ли текст формату номера'''
        # Удаляем пробелы и лишние символы
        cleaned = re.sub(r'[^АВЕКМНОРСТУХABEKMHOPCTYX0-9]', '', text.upper())

        # Проверяем длину и шаблон
        if 8 <= len(cleaned) <= 9:
            return bool(self.plate_pattern.match(cleaned))
        return False

    def normalize_plate(self, text):
        '''Нормализует номер к единому виду'''
        # Приводим к единому виду (например, всегда кириллица)
        plate = re.sub(r'[^АВЕКМНОРСТУХ0-9]', '', text.upper())

        # Грубая нормализация похожих символов
        plate = plate.replace('0', 'О').replace('6', 'В').replace('8', 'В')

        return plate

    def process_frame(self, frame):
        '''Обрабатывает один кадр и ищет номера'''
        # Распознавание текста на кадре
        ocr_results = self.reader.readtext(frame, detail=1, paragraph=False)

        # Вычисляем время в видео
        current_time = timedelta(seconds=self.frame_count / self.fps)
        time_str = str(current_time)[:10]  # HH:MM:SS.mmm

        # Обработка каждого найденного текста
        for (bbox, text, prob) in ocr_results:
            if prob < self.min_confidence:  # Пропускаем слабые предсказания
                continue

            # Валидация номера
            if self.is_valid_plate(text):
                # Нормализуем номер
                plate = self.normalize_plate(text)

                # Проверяем, не видели ли мы этот номер
                if plate not in self.seen_plates:
                    self.seen_plates.add(plate)

                    # Сохраняем результат
                    result = {
                        'timestamp': time_str,
                        'plate': plate,
                        'confidence': round(prob, 3),
                        'frame': self.frame_count,
                        'bbox': bbox
                    }

                    self.results.append(result)
                    print(f'[{time_str}] Найден номер: {plate} (уверенность: {prob:.2f})')

    def run_recognition(self):
        '''Основной метод для запуска распознавания'''
        try:
            # Открываем видео
            self.open_video()

            print('🎬 Начинаю обработку видео...')

            # Цикл по кадрам
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break  # Конец видео

                # Пропускаем кадры для экономии ресурсов
                if self.frame_count % self.frame_skip != 0:
                    self.frame_count += 1
                    continue

                # Обрабатываем кадр
                self.process_frame(frame)
                self.frame_count += 1

                # Показываем прогресс
                if self.frame_count % 100 == 0:
                    print(f'📊 Обработано кадров: {self.frame_count}')

            return True

        except Exception as e:
            print(f'❌ Ошибка при обработке: {e}')
            return False

        finally:
            self.cleanup()

    def cleanup(self):
        '''Очищает ресурсы'''
        if self.cap:
            self.cap.release()

    def get_results(self):
        '''Возвращает результаты распознавания'''
        return self.results

    def print_summary(self):
        '''Выводит сводку результатов'''
        print('\n=== Результат ===')
        print(f'Всего обработано кадров: {self.frame_count}')
        print(f'Найдено уникальных номеров: {len(self.results)}')
        print()

        for res in self.results:
            print(f'{res["timestamp"]} — {res["plate"]} (уверенность: {res["confidence"]})')

    def save_results_to_file(self, filename='результаты.json'):
        '''Сохраняет результаты в JSON файл'''
        import json

        output_data = {
            'video_path': self.video_path,
            'total_frames': self.frame_count,
            'fps': self.fps,
            'unique_plates_found': len(self.results),
            'results': self.results
        }

        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f'💾 Результаты сохранены в {filename}')


def main():
    '''Основная функция'''
    print('🚗 Система распознавания автомобильных номеров')
    print('=' * 50)

    # Путь к видео (можно изменить)
    video_path = '/Users/mac/Desktop/IT/Python/ai/CarPlateRecognition/in/1.mp4'

    try:
        # Создаем экземпляр класса
        recognizer = CarPlateRecognition(video_path, gpu=False)

        # Запускаем распознавание
        success = recognizer.run_recognition()

        if success:
            # Выводим результаты
            recognizer.print_summary()

            # Сохраняем в файл
            recognizer.save_results_to_file()
        else:
            print('❌ Распознавание завершилось с ошибкой')

    except KeyboardInterrupt:
        print('\n⏹️  Обработка прервана пользователем')
    except Exception as e:
        print(f'❌ Критическая ошибка: {e}')


if __name__ == '__main__':
    main()