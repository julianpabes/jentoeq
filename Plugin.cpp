#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <complex>
#include <optional>

constexpr int kBands = 5, kFftOrder = 12, kFft = 1 << kFftOrder, kPoints = 160;
static const char* kTypes[kBands] = { "Low cut", "Low shelf", "Bell", "Bell", "High shelf" };
static const float kFreqs[kBands] = { 30.0f, 120.0f, 500.0f, 2500.0f, 9000.0f };

static float pointFreq (float i) { return 20.0f * std::pow (1000.0f, i / (kPoints - 1)); }
static juce::String asName (const juce::String& s) { return s; }
static juce::String asName (const std::optional<juce::String>& s) { return s.value_or (juce::String()); }

static juce::IIRCoefficients design (int type, double sr, float f, float gainDb, float q)
{
    f = juce::jmin (f, (float) sr * 0.45f);
    const float g = juce::Decibels::decibelsToGain (gainDb);
    switch (type)
    {
        case 0:  return juce::IIRCoefficients::makeHighPass (sr, f, q);
        case 1:  return juce::IIRCoefficients::makeLowShelf (sr, f, q, g);
        case 4:  return juce::IIRCoefficients::makeHighShelf (sr, f, q, g);
        default: return juce::IIRCoefficients::makePeakFilter (sr, f, q, g);
    }
}

struct Eq;
// Shared by every instance loaded in the same process.
struct Hub { juce::CriticalSection lock; juce::Array<Eq*> all; };

struct Eq : juce::AudioProcessor, juce::Timer
{
    juce::AudioProcessorValueTreeState state;
    juce::SharedResourcePointer<Hub> hub;
    std::atomic<float>* raw[kBands][4];
    std::atomic<float>* checkParam;
    float now[kBands][3] {};
    juce::IIRFilter filters[2][kBands];
    std::atomic<float> ring[kFft] {};
    std::atomic<uint32_t> writePos { 0 };
    uint32_t lastPos = 0;
    int idle = 0;
    double sr = 44100.0;
    std::array<float, kPoints> spectrum {};
    std::array<float, kFft * 2> fftData {};
    juce::dsp::FFT fft { kFftOrder };
    juce::dsp::WindowingFunction<float> window { kFft, juce::dsp::WindowingFunction<float>::hann, false };
    juce::String trackName;

    static juce::String id (const char* key, int b) { return juce::String (key) + juce::String (b); }

    static juce::AudioProcessorValueTreeState::ParameterLayout makeParams()
    {
        juce::AudioProcessorValueTreeState::ParameterLayout l;
        for (int b = 0; b < kBands; ++b)
        {
            const auto n = "Band " + juce::String (b + 1) + " ";
            auto add = [&] (const char* key, const char* label, juce::NormalisableRange<float> r, float def)
            {
                l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { id (key, b), 1 }, n + label, r, def));
            };
            juce::NormalisableRange<float> freq (20.0f, 20000.0f);
            freq.setSkewForCentre (632.0f);
            add ("f", "Freq", freq, kFreqs[b]);
            add ("g", "Gain", { -18.0f, 18.0f }, 0.0f);
            add ("q", "Q", { 0.2f, 8.0f, 0.0f, 0.5f }, 0.71f);
            l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { id ("on", b), 1 }, n + "On", b != 0));
        }
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "check", 1 }, "Overlap check", true));
        return l;
    }

    Eq() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                            .withOutput ("Out", juce::AudioChannelSet::stereo())),
           state (*this, nullptr, "EQ", makeParams())
    {
        const char* keys[] = { "f", "g", "q", "on" };
        for (int b = 0; b < kBands; ++b)
            for (int k = 0; k < 4; ++k)
                raw[b][k] = state.getRawParameterValue (id (keys[k], b));
        checkParam = state.getRawParameterValue ("check");
        spectrum.fill (-100.0f);
        { const juce::ScopedLock sl (hub->lock); hub->all.add (this); }
        startTimerHz (30);
    }

    ~Eq() override
    {
        stopTimer();
        const juce::ScopedLock sl (hub->lock);
        hub->all.removeFirstMatchingValue (this);
    }

    bool checking() const { return checkParam->load() > 0.5f; }
    juce::String label() const { return trackName.isEmpty() ? "another track" : trackName; }

    void updateTrackProperties (const TrackProperties& p) override
    {
        const juce::ScopedLock sl (hub->lock);
        trackName = asName (p.name);
    }

    void prepareToPlay (double rate, int) override
    {
        sr = rate;
        for (auto& channel : filters) for (auto& f : channel) f.reset();
        for (int b = 0; b < kBands; ++b)
            for (int k = 0; k < 3; ++k) now[b][k] = raw[b][k]->load();
    }
    void releaseResources() override {}

    bool isBusesLayoutSupported (const BusesLayout& l) const override
    {
        const auto out = l.getMainOutputChannelSet();
        return out == l.getMainInputChannelSet()
            && (out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo());
    }

    using AudioProcessor::processBlock;
    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        juce::ScopedNoDenormals noDenormals;
        const int n = buf.getNumSamples(), ch = juce::jmin (2, buf.getNumChannels());
        for (int start = 0; start < n; start += 32)
        {
            const int len = juce::jmin (32, n - start);
            for (int b = 0; b < kBands; ++b)
            {
                for (int k = 0; k < 3; ++k) now[b][k] += 0.15f * (raw[b][k]->load() - now[b][k]);
                const auto c = raw[b][3]->load() > 0.5f ? design (b, sr, now[b][0], now[b][1], now[b][2])
                                                        : juce::IIRCoefficients (1, 0, 0, 1, 0, 0);
                for (int i = 0; i < ch; ++i)
                {
                    filters[i][b].setCoefficients (c);
                    filters[i][b].processSamples (buf.getWritePointer (i, start), len);
                }
            }
        }
        uint32_t w = writePos.load();
        for (int s = 0; s < n; ++s)
        {
            float mono = 0.0f;
            for (int i = 0; i < ch; ++i) mono += buf.getSample (i, s);
            ring[w++ & (kFft - 1)] = mono / (float) juce::jmax (1, ch);
        }
        writePos = w;
    }

    // Runs even with the window closed, so every track stays visible to the others.
    void timerCallback() override
    {
        const uint32_t w = writePos.load();
        idle = w != lastPos ? 0 : idle + 1;
        lastPos = w;
        if (idle > 0)
        {
            const juce::ScopedLock sl (hub->lock);
            if (idle > 5) for (auto& v : spectrum) v = juce::jmax (-100.0f, v - 3.0f);
            return;
        }
        for (int i = 0; i < kFft; ++i) fftData[(size_t) i] = ring[(w + (uint32_t) i) & (kFft - 1)];
        std::fill (fftData.begin() + kFft, fftData.end(), 0.0f);
        window.multiplyWithWindowingTable (fftData.data(), kFft);
        fft.performFrequencyOnlyForwardTransform (fftData.data());

        const float binHz = (float) sr / kFft;
        const juce::ScopedLock sl (hub->lock);
        for (int p = 0; p < kPoints; ++p)
        {
            const int lo = juce::jlimit (1, kFft / 2 - 1, (int) (pointFreq (p - 0.5f) / binHz));
            const int hi = juce::jlimit (lo, kFft / 2 - 1, (int) (pointFreq (p + 0.5f) / binHz));
            float mag = 0.0f;
            for (int i = lo; i <= hi; ++i) mag = juce::jmax (mag, fftData[(size_t) i]);
            const float db = juce::Decibels::gainToDecibels (mag * 4.0f / kFft, -100.0f);
            auto& v = spectrum[(size_t) p];
            v = db > v ? db : v * 0.8f + db * 0.2f;
        }
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "Overlap EQ"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}
    void getStateInformation (juce::MemoryBlock& m) override
    {
        if (auto xml = state.copyState().createXml()) copyXmlToBinary (*xml, m);
    }
    void setStateInformation (const void* d, int n) override
    {
        if (auto xml = getXmlFromBinary (d, n)) state.replaceState (juce::ValueTree::fromXml (*xml));
    }
};

struct Editor : juce::AudioProcessorEditor, juce::Timer
{
    using Attach = juce::AudioProcessorValueTreeState::ButtonAttachment;
    const juce::Colour accent { 0xffffb532 }, red { 0xffff4545 }, cyan { 0xff55c8dc };
    Eq& eq;
    juce::TextButton bands[kBands], check { "Overlap check" };
    std::unique_ptr<Attach> attach[kBands + 1];
    const juce::Rectangle<float> plot { 10.0f, 36.0f, 700.0f, 320.0f };
    int sel = 2;
    bool dragging = false;

    Editor (Eq& e) : AudioProcessorEditor (e), eq (e)
    {
        auto setup = [this] (juce::TextButton& b, const juce::String& param, std::unique_ptr<Attach>& a)
        {
            b.setClickingTogglesState (true);
            b.setColour (juce::TextButton::buttonColourId, juce::Colour (0xff4d4d4d));
            b.setColour (juce::TextButton::buttonOnColourId, accent);
            b.setColour (juce::TextButton::textColourOnId, juce::Colours::black);
            addAndMakeVisible (b);
            a = std::make_unique<Attach> (eq.state, param, b);
        };
        for (int b = 0; b < kBands; ++b)
        {
            bands[b].setButtonText (juce::String (b + 1) + "  " + kTypes[b]);
            setup (bands[b], Eq::id ("on", b), attach[b]);
            bands[b].onClick = [this, b] { sel = b; };
            bands[b].setBounds (10 + b * 114, 366, 108, 28);
        }
        setup (check, "check", attach[kBands]);
        check.setBounds (590, 366, 120, 28);
        setSize (720, 404);
        startTimerHz (30);
    }

    float val (const char* k, int b) const { return eq.state.getRawParameterValue (Eq::id (k, b))->load(); }
    juce::RangedAudioParameter* param (const char* k, int b) { return eq.state.getParameter (Eq::id (k, b)); }
    static void set (juce::RangedAudioParameter* p, float v) { p->setValueNotifyingHost (p->convertTo0to1 (v)); }

    float xOf (float f) const { return plot.getX() + plot.getWidth() * std::log (f / 20.0f) / std::log (1000.0f); }
    float yOf (float gain) const { return plot.getCentreY() - gain / 18.0f * plot.getHeight() * 0.5f; }
    juce::Point<float> node (int b) const { return { xOf (val ("f", b)), yOf (b == 0 ? 0.0f : val ("g", b)) }; }

    void paint (juce::Graphics& g) override
    {
        g.fillAll (juce::Colour (0xff363636));
        g.setColour (juce::Colour (0xff1e1e1e));
        g.fillRect (plot);
        g.setFont (12.0f);
        for (float f : { 100.0f, 1000.0f, 10000.0f })
        {
            g.setColour (juce::Colour (0xff383838));
            g.drawVerticalLine ((int) xOf (f), plot.getY(), plot.getBottom());
            g.setColour (juce::Colours::grey);
            g.drawText (f < 1000.0f ? "100" : f < 10000.0f ? "1k" : "10k", (int) xOf (f) + 3, (int) plot.getBottom() - 16, 30, 14, juce::Justification::left);
        }
        g.setColour (juce::Colour (0xff484848));
        g.drawHorizontalLine ((int) yOf (0), plot.getX(), plot.getRight());

        std::array<float, kPoints> mine {}, clash {};
        juce::StringArray names;
        {
            const juce::ScopedLock sl (eq.hub->lock);
            mine = eq.spectrum;
            if (eq.checking())
                for (auto* other : eq.hub->all)
                {
                    if (other == &eq || ! other->checking()) continue;
                    int hits = 0;
                    for (size_t p = 0; p < kPoints; ++p)
                    {
                        const float a = mine[p], b = other->spectrum[p];
                        const float diff = std::abs (a - b), quiet = juce::jmin (a, b);
                        if (quiet < -55.0f || diff > 12.0f) continue;
                        clash[p] = juce::jmax (clash[p], (1.0f - diff / 12.0f) * juce::jlimit (0.0f, 1.0f, (quiet + 55.0f) / 20.0f));
                        ++hits;
                    }
                    if (hits > 3) names.addIfNotAlreadyThere (other->label());
                }
        }

        const float step = plot.getWidth() / (kPoints - 1);
        {
            juce::Graphics::ScopedSaveState save (g);
            g.reduceClipRegion (plot.toNearestInt());

            juce::Path spec, curve;
            spec.startNewSubPath (plot.getX(), plot.getBottom());
            for (int p = 0; p < kPoints; ++p)
            {
                const float x = plot.getX() + p * step;
                const float y = juce::jmap (juce::jlimit (-90.0f, 0.0f, mine[(size_t) p]), -90.0f, 0.0f, plot.getBottom(), plot.getY());
                spec.lineTo (x, y);
                if (clash[(size_t) p] > 0.0f)
                {
                    g.setColour (red.withAlpha (0.3f + 0.6f * clash[(size_t) p]));
                    g.fillRect (x - step * 0.5f, y, step, plot.getBottom() - y);
                }

                const double f = pointFreq ((float) p);
                const auto z = std::polar (1.0, -juce::MathConstants<double>::twoPi * f / eq.sr);
                double db = 0.0;
                for (int b = 0; b < kBands; ++b)
                {
                    if (val ("on", b) < 0.5f) continue;
                    const auto co = design (b, eq.sr, val ("f", b), val ("g", b), val ("q", b));
                    const float* c = co.coefficients;
                    const auto h = ((double) c[0] + (double) c[1] * z + (double) c[2] * z * z)
                                 / (1.0 + (double) c[3] * z + (double) c[4] * z * z);
                    db += juce::Decibels::gainToDecibels (std::abs (h), -100.0);
                }
                if (p == 0) curve.startNewSubPath (x, yOf ((float) db));
                else        curve.lineTo (x, yOf ((float) db));
            }
            spec.lineTo (plot.getRight(), plot.getBottom());
            g.setColour (cyan.withAlpha (0.18f));
            g.fillPath (spec);
            g.setColour (accent);
            g.strokePath (curve, juce::PathStrokeType (2.0f));
        }

        for (int b = 0; b < kBands; ++b)
        {
            if (val ("on", b) < 0.5f) continue;
            const auto r = juce::Rectangle<float> (18.0f, 18.0f).withCentre (node (b));
            g.setColour (b == sel ? accent : juce::Colour (0xff808080));
            g.fillEllipse (r);
            g.setColour (juce::Colours::black);
            g.drawText (juce::String (b + 1), r, juce::Justification::centred);
        }

        g.setColour (juce::Colours::lightgrey);
        g.drawText (juce::String (kTypes[sel]) + "   " + juce::String (juce::roundToInt (val ("f", sel))) + " Hz   "
                        + (sel == 0 ? juce::String() : juce::String (val ("g", sel), 1) + " dB   ")
                        + "Q " + juce::String (val ("q", sel), 2),
                    10, 8, 300, 20, juce::Justification::left);
        if (! names.isEmpty())
        {
            g.setColour (red);
            g.drawText ("Overlapping with " + names.joinIntoString (", "), 310, 8, 400, 20, juce::Justification::right);
        }
    }

    void mouseDown (const juce::MouseEvent& e) override
    {
        for (int b = 0; b < kBands; ++b)
            if (val ("on", b) > 0.5f && node (b).getDistanceFrom (e.position) < 14.0f)
            {
                sel = b;
                dragging = true;
                param ("f", b)->beginChangeGesture();
                param ("g", b)->beginChangeGesture();
                return;
            }
    }
    void mouseDrag (const juce::MouseEvent& e) override
    {
        if (! dragging) return;
        const float t = juce::jlimit (0.0f, 1.0f, (e.position.x - plot.getX()) / plot.getWidth());
        set (param ("f", sel), 20.0f * std::pow (1000.0f, t));
        if (sel != 0)
            set (param ("g", sel), juce::jlimit (-18.0f, 18.0f, (plot.getCentreY() - e.position.y) / (plot.getHeight() * 0.5f) * 18.0f));
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        if (! dragging) return;
        dragging = false;
        param ("f", sel)->endChangeGesture();
        param ("g", sel)->endChangeGesture();
    }
    void mouseDoubleClick (const juce::MouseEvent& e) override
    {
        if (node (sel).getDistanceFrom (e.position) < 14.0f) set (param ("g", sel), 0.0f);
    }
    void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails& w) override
    {
        auto* q = param ("q", sel);
        q->beginChangeGesture();
        set (q, juce::jlimit (0.2f, 8.0f, val ("q", sel) * std::pow (2.0f, w.deltaY)));
        q->endChangeGesture();
    }
    void timerCallback() override { repaint(); }
};

juce::AudioProcessorEditor* Eq::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Eq(); }
