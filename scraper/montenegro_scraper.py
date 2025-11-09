import asyncio
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from playwright.async_api import async_playwright
from bs4 import BeautifulSoup


@dataclass
class ScraperConfig:
    base_url: str = "https://sudovi.me/sdvi/odluke"
    search_term: str = ""
    max_results: int = 2000
    output_dir: str = "."
    log_level: str = "INFO"

    cookie_dialog_selector: str = ".gdpr-dialog"
    cookie_accept_button: str = "button.gdpr-button-accept"
    advanced_search_tab: str = 'div.q-tab:has-text("Napredna pretraga")'
    decision_type_combobox: str = 'div[role="combobox"][aria-label="Vrsta odluke"]'
    search_input: str = 'input[aria-label="Pretraga odluke"]'
    search_button: str = 'span.q-btn__content:has-text("Pretraga")'
    result_links: str = "a[data-v-27f7abb3]"
    judgment_article: str = "article[data-v-7a7c2765]"

    default_timeout: int = 10000
    page_load_timeout: int = 15000
    element_wait_timeout: int = 5000
    short_wait: int = 3000


class MontenegroCourtscraper:
    def __init__(self, config: Optional[ScraperConfig] = None):
        self.config = config or ScraperConfig()
        self._setup_logging()
        self.output_dir = Path(self.config.output_dir).resolve()
        self.output_dir.mkdir(exist_ok=True)
        self.logger.info(f"Output directory: {self.output_dir}")
        self.logger.info(
            f"Configuration: max_results={self.config.max_results}, "
            f"search_term='{self.config.search_term}', "
            f"log_level={self.config.log_level}"
        )

    def _setup_logging(self):
        self.logger = logging.getLogger(__name__)
        log_level = getattr(logging, self.config.log_level.upper(), logging.INFO)
        self.logger.setLevel(log_level)

        handler = logging.StreamHandler()
        handler.setLevel(log_level)
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        handler.setFormatter(formatter)

        if not self.logger.handlers:
            self.logger.addHandler(handler)

    def clean_judgment_text(self, text: str) -> str:
        if not text:
            return text

        try:
            soup = BeautifulSoup(text, "html.parser")
            text = soup.get_text()

            text = re.sub(
                r"\.[\w\d-]+\{[^}]*\}", "", text, flags=re.MULTILINE | re.DOTALL
            )
            text = re.sub(
                r"<style[^>]*>.*?</style>",
                "",
                text,
                flags=re.MULTILINE | re.DOTALL | re.IGNORECASE,
            )

            # Remove inline CSS properties
            css_properties = [
                r"white-space-collapsing:\s*[^;]*;?",
                r"background:\s*[^;]*;?",
                r"margin:\s*[^;]*;?",
                r"width:\s*[^;]*;?",
                r"padding-top:\s*[^;]*;?",
                r"color:\s*[^;]*;?",
                r"font-family:\s*[^;]*;?",
                r"font-weight:\s*[^;]*;?",
                r"font-size:\s*[^;]*;?",
            ]

            for prop_pattern in css_properties:
                text = re.sub(
                    prop_pattern, "", text, flags=re.MULTILINE | re.IGNORECASE
                )

            # Remove CSS artifacts (color codes and units)
            text = re.sub(r"#[0-9A-Fa-f]{3,6}", "", text)  # Color codes
            text = re.sub(
                r"\d+(\.\d+)?\s*(mm|pt|px|em|rem|%|in|cm|ex|ch|vw|vh|vmin|vmax)",
                "",
                text,
            )  # CSS units

            # Process lines and filter out CSS/formatting lines
            lines = text.split("\n")
            cleaned_lines = []

            for line in lines:
                line = line.strip()
                if not line or self._is_css_line(line):
                    continue
                cleaned_lines.append(line)

            # Rebuild text with proper paragraph spacing
            text = "\n\n".join(cleaned_lines)

            # Clean up formatting issues
            text = re.sub(r"\n{3,}", "\n\n", text)  # Limit consecutive newlines
            text = re.sub(r"[ \t]+", " ", text)  # Normalize spaces

            return text.strip()

        except Exception as e:
            self.logger.warning(f"Error during text cleaning: {e}")
            return text

    def _is_css_line(self, line: str) -> bool:
        css_indicators = [
            "white-space-collapsing",
            "background:#fff",
            "margin:0",
            "font-family:",
            "font-weight:",
            "font-size:",
            "color:#",
            ".span",
            ".window",
            ".page",
            ".b1{",
            "preserve",
            "Arial",
        ]

        line_lower = line.lower()
        return any(indicator in line_lower for indicator in css_indicators)

    async def run(self) -> None:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=False)
            page = await browser.new_page()

            try:
                self.logger.info(f"Navigating to {self.config.base_url}")
                await page.goto(self.config.base_url)
                await page.wait_for_load_state("networkidle")
                await page.wait_for_selector(
                    "body", state="visible", timeout=self.config.default_timeout
                )

                await self.handle_cookies(page)
                await self.perform_search(page)
                await self.process_results(page)

            except Exception as e:
                self.logger.error(f"Error during scraping: {e}")
                raise
            finally:
                await browser.close()

    async def handle_cookies(self, page) -> None:
        self.logger.debug("Checking for cookie dialog...")

        try:
            cookie_dialog = await page.wait_for_selector(
                self.config.cookie_dialog_selector, timeout=self.config.short_wait
            )

            if cookie_dialog:
                self.logger.info("Cookie dialog found, clicking accept...")
                accept_button = await page.query_selector(
                    self.config.cookie_accept_button
                )
                if accept_button:
                    await accept_button.click()
                    await page.wait_for_selector(
                        self.config.cookie_dialog_selector,
                        state="hidden",
                        timeout=self.config.element_wait_timeout,
                    )
                    self.logger.info("Cookie dialog accepted")
                else:
                    self.logger.warning("Accept button not found")
            else:
                self.logger.debug("No cookie dialog found")

        except Exception as e:
            self.logger.debug(f"No cookie dialog or error handling cookies: {e}")

    async def select_presuda_option(self, page) -> None:
        try:
            label_selector = (
                'label.q-field.q-select:has(.q-field__label:has-text("Vrsta odluke"))'
            )
            await page.wait_for_selector(
                label_selector, state="visible", timeout=self.config.default_timeout
            )

            combo_label = page.locator(label_selector)
            await combo_label.scroll_into_view_if_needed()
            await combo_label.click()

            await page.wait_for_selector(
                ".q-menu", state="visible", timeout=self.config.element_wait_timeout
            )

            presuda_selectors = [
                'div.q-item:has-text("Presuda")',
                'div[role="option"]:has-text("Presuda")',
                '.q-menu div:has-text("Presuda")',
                'div.q-item-label:has-text("Presuda")',
            ]
            option_clicked = False
            for selector in presuda_selectors:
                try:
                    await page.wait_for_selector(selector, timeout=2000)
                    await page.click(selector)
                    option_clicked = True
                    self.logger.info("Successfully selected 'Presuda' option")
                    break
                except:
                    continue

            if not option_clicked:
                self.logger.warning("Could not find 'Presuda' option in dropdown")

            # Wait for dropdown to close before continuing
            await page.wait_for_selector(
                ".q-menu", state="hidden", timeout=self.config.element_wait_timeout
            )

        except Exception as e:
            self.logger.error(f"Error selecting Presuda option: {e}")
            raise

    async def perform_search(self, page) -> None:
        self.logger.info("Performing search...")

        self.logger.info("Clicking 'Napredna pretraga' tab...")
        await page.click(self.config.advanced_search_tab)
        await page.wait_for_selector(
            'div.q-tab-panel:has-text("Vrsta odluke")',
            state="visible",
            timeout=self.config.default_timeout,
        )

        self.logger.info("Selecting 'Presuda' from decision type dropdown...")
        await self.select_presuda_option(page)

        self.logger.info(f"Filling search field with '{self.config.search_term}'...")
        search_input = await page.wait_for_selector(
            self.config.search_input, timeout=self.config.default_timeout
        )
        await search_input.fill(self.config.search_term)

        self.logger.info("Clicking search button...")
        await page.click(self.config.search_button)

        self.logger.info("Waiting for search results...")
        await page.wait_for_load_state("networkidle")
        await page.wait_for_selector(
            f"{self.config.result_links}, .q-no-results",
            timeout=self.config.page_load_timeout,
        )

        self.logger.info("Search results loaded successfully")

    async def process_results(self, page) -> None:
        self.logger.info(f"Processing first {self.config.max_results} results...")

        result_links = await page.query_selector_all(self.config.result_links)

        if not result_links:
            self.logger.warning("No search results found!")
            return

        # Process only the first N results (skip first if it's header/navigation)
        results_to_process = result_links[1 : 1 + self.config.max_results]
        self.logger.info(
            f"Found {len(result_links)} total results, processing first {len(results_to_process)}"
        )

        for i, result_link in enumerate(results_to_process):
            await self.process_single_result(page, result_link, i + 1)

    async def process_single_result(self, page, result_link, index: int) -> None:
        self.logger.info(f"--- Processing Result {index} ---")

        try:
            court_name = await self.extract_text(result_link, "label")
            case_number = await self.extract_text(result_link, "span.center span")
            date = await self.extract_text(result_link, "label.lower span")

            self.logger.info(f"Court: {court_name}, Case: {case_number}, Date: {date}")

            async with page.context.expect_page() as new_page_info:
                await result_link.click()

            # Get the new page that opened
            new_page = await new_page_info.value
            await new_page.wait_for_load_state("networkidle")
            # Wait for content to be visible
            await new_page.wait_for_selector(
                self.config.judgment_article,
                state="visible",
                timeout=self.config.default_timeout,
            )

            # Try to find the judgment content in the new page
            judgment_text = await self.extract_judgment_text(new_page)

            # Close the new page after extracting content
            await new_page.close()

            if judgment_text:
                self.logger.info(
                    f"Extracted {len(judgment_text)} characters of judgment text"
                )
                # Save to file
                filename = await self.save_judgment(case_number, judgment_text, index)
                if filename:
                    self.logger.info(f"Successfully saved judgment to: {filename}")
                else:
                    self.logger.error("Failed to save judgment")
            else:
                self.logger.warning("No judgment text found!")

            # Brief pause between requests to be respectful
            await page.wait_for_timeout(500)

        except Exception as e:
            self.logger.error(f"Error processing result {index}: {e}")

    async def extract_text(self, element, selector: str) -> str:
        try:
            sub_element = await element.query_selector(selector)
            if sub_element:
                text = await sub_element.text_content()
                return text.strip() if text else "unknown"
            return "unknown"
        except Exception as e:
            self.logger.debug(f"Error extracting text with selector '{selector}': {e}")
            return "unknown"

    async def extract_judgment_text(self, page) -> Optional[str]:
        try:
            article = await page.wait_for_selector(
                self.config.judgment_article, timeout=self.config.element_wait_timeout
            )

            if article:
                judgment_text = await article.text_content()
                text = judgment_text.strip() if judgment_text else None
                self.logger.debug(
                    f"Successfully extracted {len(text) if text else 0} characters from main article"
                )
                return text

            self.logger.warning("No article content found on page")
            return None

        except Exception as e:
            self.logger.error(f"Error extracting judgment text: {e}")
            return None

    async def save_judgment(
        self,
        case_number: str,
        judgment_text: str,
        index: int,
    ) -> Optional[Path]:
        try:
            # Clean the judgment text
            cleaned_text = self.clean_judgment_text(judgment_text)

            # Create safe filename
            if case_number and case_number != "unknown":
                safe_case_number = case_number.replace("/", "_").replace(" ", "_")
                filename = f"judgment_{safe_case_number}.txt"
            else:
                filename = f"judgment_result_{index}.txt"

            # Full path to output file
            filepath = self.output_dir / filename
            self.logger.debug(f"Saving judgment to: {filepath}")

            with open(filepath, "w", encoding="utf-8") as f:
                f.write(cleaned_text)

            # Verify file was created
            if filepath.exists():
                file_size = filepath.stat().st_size
                self.logger.info(
                    f"File saved successfully: {filepath} ({file_size} bytes)"
                )
            else:
                self.logger.error(f"File was not created: {filepath}")
                return None

            return filepath

        except Exception as e:
            self.logger.error(f"Error saving judgment {index}: {e}")
            return None


async def main():
    config = ScraperConfig(
        search_term="kriv je",
        max_results=100,
        output_dir="./judgments"
    )

    scraper = MontenegroCourtscraper(config)
    try:
        await scraper.run()
        scraper.logger.info("Scraping completed successfully!")
    except Exception as e:
        scraper.logger.error(f"Scraping failed: {e}")
        raise


if __name__ == "__main__":
    asyncio.run(main())
