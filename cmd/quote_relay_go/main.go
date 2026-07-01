package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"net/http"
	"time"
)

type QuoteEvent struct {
	Ticker        string    `json:"ticker"`
	Timestamp     time.Time `json:"timestamp"`
	Open          float64   `json:"open"`
	High          float64   `json:"high"`
	Low           float64   `json:"low"`
	Close         float64   `json:"close"`
	Volume        float64   `json:"volume"`
	NewsSentiment float64   `json:"news_sentiment"`
	NewsCount     int       `json:"news_count"`
}

func main() {
	endpoint := flag.String("endpoint", "http://localhost:8000/quotes", "FastAPI /quotes endpoint")
	ticker := flag.String("ticker", "AAPL", "Ticker symbol to stream")
	interval := flag.Duration("interval", time.Second, "Publish interval")
	flag.Parse()

	client := &http.Client{Timeout: 3 * time.Second}
	price := 190.0
	rng := rand.New(rand.NewSource(42))
	tick := time.NewTicker(*interval)
	defer tick.Stop()

	for range tick.C {
		ret := rng.NormFloat64() * 0.002
		open := price
		close := price * math.Exp(ret)
		spread := math.Abs(rng.NormFloat64()*0.0015) + 0.002
		quote := QuoteEvent{
			Ticker:        *ticker,
			Timestamp:     time.Now().UTC(),
			Open:          open,
			High:          math.Max(open, close) * (1 + spread),
			Low:           math.Min(open, close) * (1 - spread),
			Close:         close,
			Volume:        2_000_000 + rng.Float64()*1_000_000,
			NewsSentiment: math.Tanh(rng.NormFloat64() * 0.45),
			NewsCount:     3 + rng.Intn(6),
		}
		price = close

		body, err := json.Marshal(quote)
		if err != nil {
			log.Printf("marshal quote: %v", err)
			continue
		}
		resp, err := client.Post(*endpoint, "application/json", bytes.NewReader(body))
		if err != nil {
			log.Printf("post quote: %v", err)
			continue
		}
		var payload map[string]any
		_ = json.NewDecoder(resp.Body).Decode(&payload)
		_ = resp.Body.Close()
		fmt.Printf("%s status=%d signal=%v p_up=%v\n", quote.Ticker, resp.StatusCode, payload["action"], payload["probability_up"])
	}
}

