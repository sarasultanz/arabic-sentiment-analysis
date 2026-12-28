import unittest

from src.preprocessing import clean_arabic


class ArabicPreprocessingTests(unittest.TestCase):
    def test_normalizes_arabic_letters_and_removes_diacritics(self):
        self.assertEqual(clean_arabic("إِبْداعٌ"), "ابداع")

    def test_removes_urls_punctuation_and_digits(self):
        self.assertEqual(
            clean_arabic("رائع جدًا! 123 https://example.com"),
            "رائع جدا",
        )

    def test_normalizes_whitespace(self):
        self.assertEqual(clean_arabic("  الخدمة   ممتازة  "), "الخدمة ممتازة")


if __name__ == "__main__":
    unittest.main()
