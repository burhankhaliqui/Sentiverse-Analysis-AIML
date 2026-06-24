# Technical Report

## Overview

SentiVerse AI is a multilingual, voice-enabled, agentic sentiment and emotion intelligence platform. It supports Urdu/Nastaliq, Roman Urdu, English, Hinglish, and code-switched text.

## System Components

- Dataset ingestion and schema detection
- Excel-to-CSV conversion
- Multilingual cleaning and normalization
- Urdu and Roman Urdu lexicon features
- Code-switching and script detection
- Hybrid TF-IDF plus engineered-feature ML models
- Transformer fine-tuning module for XLM-R/mBERT
- Agentic reasoning and self-correction
- Explainability and dataset reference mapping
- Whisper-compatible voice pipeline
- FastAPI backend
- Electron desktop dashboard

## Final Dataset

The rebuilt dataset contains over one million normalized rows after duplicate removal, including the new Urdu Tweets Dataset. Every row preserves source traceability.

## Feature Engineering

The final feature table contains 55 columns, including identifiers, labels, source columns, and high-quality engineered features for lexical, Urdu, Roman Urdu, sentiment, emotion, emoji, punctuation, confidence, and code-switching signals.

## Modeling

The strongest current classical model is the hybrid Logistic Regression pipeline using TF-IDF plus engineered features. Transformer fine-tuning code is implemented and ready for GPU or CPU-safe sample training.

## Verified Runtime Update

The 2026-05-18 verification run rebuilt 1,006,774 dataset rows and a 55-column feature file, retrained all classical models, trained the CPU-safe MLP, verified the Cardiff XLM-R transformer cache, and checked the FastAPI/Electron runtime surfaces. See `reports/runtime_verification.md` for command-level details.
