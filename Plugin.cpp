#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <complex>
#include <optional>
#include <map>

constexpr int kBands = 8, kFftOrder = 12, kFft = 1 << kFftOrder, kPoints = 160;
static const char* kTypes[6] = { "Bell", "Low shelf", "High shelf", "Low cut", "High cut", "Notch" };
static const float kFreqs[kBands] = { 30, 120, 500, 2500, 9000, 250, 5000, 16000 };
static const int kDefType[kBands] = { 3, 1, 0, 0, 2, 0, 0, 4 };
static float pointFreq (float i) { return 20.0f * std::pow (1000.0f, i / (kPoints - 1)); }
static juce::String asName (const juce::String& s) { return s; }
static juce::String asName (const std::optional<juce::String>& s) { return s.value_or (juce::String()); }

static juce::IIRCoefficients design (int type, double sr, float f, float gainDb, float q)
{
    f = juce::jmin (f, (float) sr * 0.45f);
    const float g = juce::Decibels::decibelsToGain (gainDb);
    switch (type)
    {
        case 3:  return juce::IIRCoefficients::makeHighPass (sr, f, q);
        case 4:  return juce::IIRCoefficients::makeLowPass (sr, f, q);
        case 5:  return juce::IIRCoefficients::makeNotchFilter (sr, f, q);
        case 1:  return juce::IIRCoefficients::makeLowShelf (sr, f, q, g);
        case 2:  return juce::IIRCoefficients::makeHighShelf (sr, f, q, g);
        default: return juce::IIRCoefficients::makePeakFilter (sr, f, q, g);
    }
}

struct Eq;
// Shared by every instance loaded in the same process.
struct Hub { juce::CriticalSection lock; juce::Array<Eq*> all; int serial = 0; };

struct Eq : juce::AudioProcessor, juce::Timer
{
    juce::AudioProcessorValueTreeState state;
    juce::SharedResourcePointer<Hub> hub;
    std::atomic<float>* raw[kBands][5];
    int colourIndex = 0;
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
            l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { id ("on", b), 1 }, n + "On", b >= 1 && b <= 4));
            l.add (std::make_unique<juce::AudioParameterChoice> (juce::ParameterID { id ("t", b), 1 }, n + "Type",
                   juce::StringArray (kTypes, 6), kDefType[b]));
        }
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "check", 1 }, "Overlap check", true));
        return l;
    }

    Eq() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                            .withOutput ("Out", juce::AudioChannelSet::stereo())),
           state (*this, nullptr, "EQ", makeParams())
    {
        const char* keys[] = { "f", "g", "q", "on", "t" };
        for (int b = 0; b < kBands; ++b)
            for (int k = 0; k < 5; ++k)
                raw[b][k] = state.getRawParameterValue (id (keys[k], b));
        checkParam = state.getRawParameterValue ("check");
        spectrum.fill (-100.0f);
        { const juce::ScopedLock sl (hub->lock); colourIndex = hub->serial++; hub->all.add (this); }
        startTimerHz (30);
    }

    ~Eq() override
    {
        stopTimer();
        const juce::ScopedLock sl (hub->lock);
        hub->all.removeFirstMatchingValue (this);
    }

    bool checking() const { return checkParam->load() > 0.5f; }
    juce::String label() const { return trackName.isEmpty() ? "Track " + juce::String (colourIndex + 1) : trackName; }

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
                const auto c = raw[b][3]->load() > 0.5f ? design ((int) raw[b][4]->load(), sr, now[b][0], now[b][1], now[b][2])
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
    using Curve = std::array<float, kPoints>;
    Eq& eq;
    Eq* target;                      // the instance being edited from this window
    std::map<Eq*, Curve> heat;       // held clash strength per track
    juce::Array<Eq*> hidden;
    const juce::Rectangle<float> plot { 196.0f, 34.0f, 714.0f, 370.0f };
    int sel = 2, scroll = 0;
    bool dragging = false;

    Editor (Eq& e) : AudioProcessorEditor (e), eq (e), target (&e)
    {
        setResizable (true, true);
        setResizeLimits (736, 400, 1840, 1000);
        getConstrainer()->setFixedAspectRatio (1.84);
        setSize (920, 500);
        startTimerHz (30);
    }

    Eq& t()
    {
        const juce::ScopedLock sl (eq.hub->lock);
        if (! eq.hub->all.contains (target)) { target = &eq; dragging = false; }
        return *target;
    }
    float scale() const { return (float) getWidth() / 920.0f; }
    static juce::Colour colour (const Eq& e)
    {
        static const juce::uint32 c[] = { 0xffffb532, 0xff4fd1ff, 0xff8ee35b, 0xffc58bff, 0xff3ee6c1, 0xffff8fc7, 0xfff2e85c, 0xff7d9bff };
        return juce::Colour (c[e.colourIndex % 8]);
    }
    static float val (Eq& e, const char* k, int b) { return e.state.getRawParameterValue (Eq::id (k, b))->load(); }
    float val (const char* k, int b) { return val (t(), k, b); }
    static void set (juce::RangedAudioParameter* p, float v) { p->setValueNotifyingHost (p->convertTo0to1 (v)); }
    juce::RangedAudioParameter* param (const juce::String& id) { return t().state.getParameter (id); }
    void change (const juce::String& id, float v)
    {
        auto* p = param (id);
        p->beginChangeGesture(); set (p, v); p->endChangeGesture();
    }

    float xOf (float f) const { return plot.getX() + plot.getWidth() * std::log (f / 20.0f) / std::log (1000.0f); }
    float yOf (float gain) const { return plot.getCentreY() - gain / 18.0f * plot.getHeight() * 0.5f; }
    float specY (float db) const { return juce::jmap (juce::jlimit (-90.0f, 0.0f, db), -90.0f, 0.0f, plot.getBottom(), plot.getY()); }
    float xAt (int p) const { return plot.getX() + (float) p * plot.getWidth() / (kPoints - 1); }
    float freqAt (float x) const { return 20.0f * std::pow (1000.0f, juce::jlimit (0.0f, 1.0f, (x - plot.getX()) / plot.getWidth())); }
    float gainAt (float y) const { return juce::jlimit (-18.0f, 18.0f, (plot.getCentreY() - y) / (plot.getHeight() * 0.5f) * 18.0f); }
    juce::Point<float> node (int b) { return { xOf (val ("f", b)), yOf (val ("t", b) < 2.5f ? val ("g", b) : 0.0f) }; }
    static juce::Rectangle<float> row (int i) { return { 8.0f, 34.0f + (float) i * 46.0f, 180.0f, 42.0f }; }
    static juce::Rectangle<float> chip (int i) { return { 196.0f + (float) i * 90.0f, 466.0f, 86.0f, 26.0f }; }
    int nodeAt (juce::Point<float> pos)
    {
        for (int b = 0; b < kBands; ++b)
            if (val ("on", b) > 0.5f && node (b).getDistanceFrom (pos) < 14.0f) return b;
        return -1;
    }

    juce::Path response (Eq& e)
    {
        juce::Path path;
        for (int p = 0; p < kPoints; ++p)
        {
            const auto z = std::polar (1.0, -juce::MathConstants<double>::twoPi * pointFreq ((float) p) / e.sr);
            double db = 0.0;
            for (int b = 0; b < kBands; ++b)
            {
                if (val (e, "on", b) < 0.5f) continue;
                const auto co = design ((int) val (e, "t", b), e.sr, val (e, "f", b), val (e, "g", b), val (e, "q", b));
                const float* c = co.coefficients;
                const auto h = ((double) c[0] + (double) c[1] * z + (double) c[2] * z * z)
                             / (1.0 + (double) c[3] * z + (double) c[4] * z * z);
                db += juce::Decibels::gainToDecibels (std::abs (h), -100.0);
            }
            if (p == 0) path.startNewSubPath (xAt (p), yOf ((float) db));
            else        path.lineTo (xAt (p), yOf ((float) db));
        }
        return path;
    }

    void paint (juce::Graphics& g) override
    {
        Eq& e = t();
        g.addTransform (juce::AffineTransform::scale (scale()));
        g.fillAll (juce::Colour (0xff2b2b2b));
        g.setColour (juce::Colour (0xff171717));
        g.fillRect (plot);
        g.setFont (12.0f);
        for (int f : { 50, 100, 200, 500, 1000, 2000, 5000, 10000 })
        {
            const float x = xOf ((float) f);
            g.setColour (juce::Colour (0xff2e2e2e));
            g.drawVerticalLine ((int) x, plot.getY(), plot.getBottom());
            g.setColour (juce::Colours::grey);
            g.drawText (f < 1000 ? juce::String (f) : juce::String (f / 1000) + "k", (int) x + 3, (int) plot.getBottom() - 16, 30, 14, juce::Justification::left);
        }
        for (int db : { -12, -6, 0, 6, 12 })
        {
            g.setColour (juce::Colour (db == 0 ? 0xff555555 : 0xff2e2e2e));
            g.drawHorizontalLine ((int) yOf ((float) db), plot.getX(), plot.getRight());
            g.setColour (juce::Colours::grey);
            g.drawText (juce::String (db), (int) plot.getRight() - 30, (int) yOf ((float) db) - 14, 26, 14, juce::Justification::right);
        }

        const juce::ScopedLock sl (eq.hub->lock);
        const Curve mine = e.spectrum;
        Curve combined {};
        std::vector<std::pair<juce::Path, juce::Colour>> lines;
        int lane = 0, index = 0;
        for (auto* o : eq.hub->all)
        {
            const bool current = o == &e, shown = current || ! hidden.contains (o);
            float worst = 0.0f;
            int worstP = 0;
            if (! current)
            {
                auto& h = heat[o];
                for (int p = 0; p < kPoints; ++p)
                {
                    const float a = mine[(size_t) p], b = o->spectrum[(size_t) p];
                    const float diff = std::abs (a - b), quiet = juce::jmin (a, b);
                    float s = 0.0f;
                    if (e.checking() && o->checking() && quiet > -55.0f && diff < 12.0f)
                        s = (1.0f - diff / 12.0f) * juce::jlimit (0.0f, 1.0f, (quiet + 55.0f) / 30.0f);
                    auto& held = h[(size_t) p];
                    held = juce::jmax (s, held * 0.92f);
                    if (shown) combined[(size_t) p] = juce::jmax (combined[(size_t) p], held);
                    if (held > worst) { worst = held; worstP = p; }
                }
                if (shown && worst > 0.1f && lane < 5)
                {
                    for (int p = 0; p < kPoints; ++p)
                    {
                        g.setColour (colour (*o).withAlpha (0.08f + 0.92f * h[(size_t) p]));
                        g.fillRect (xAt (p), 408.0f + (float) lane * 11.0f, plot.getWidth() / (kPoints - 1) + 0.5f, 9.0f);
                    }
                    g.setColour (colour (*o));
                    g.drawText (o->label(), 100, 406 + lane * 11, 90, 12, juce::Justification::right);
                    ++lane;
                }
            }

            const int slot = index++ - scroll;
            if (slot >= 0 && slot < 8)
            {
                const auto r = row (slot);
                g.setColour (juce::Colour (current ? 0xff4a4a4a : 0xff353535));
                g.fillRect (r);
                const juce::Rectangle<float> box (r.getX() + 8.0f, r.getY() + 14.0f, 14.0f, 14.0f);
                g.setColour (colour (*o));
                if (shown) g.fillRect (box); else g.drawRect (box, 1.5f);
                g.setColour (juce::Colours::white);
                g.drawText (o->label(), (int) r.getX() + 30, (int) r.getY() + 5, 145, 16, juce::Justification::left);
                const bool clashing = worst > 0.1f;
                g.setColour (clashing ? juce::Colour (0xffff6b5e) : juce::Colours::grey);
                g.drawText (current ? juce::String ("Editing") : clashing ? "Clash near " + juce::String (juce::roundToInt (pointFreq ((float) worstP))) + " Hz" : juce::String ("No clash"),
                            (int) r.getX() + 30, (int) r.getY() + 22, 145, 16, juce::Justification::left);
            }

            if (! shown) continue;
            if (! current)
            {
                juce::Path spec;
                spec.startNewSubPath (xAt (0), specY (o->spectrum[0]));
                for (int p = 1; p < kPoints; ++p) spec.lineTo (xAt (p), specY (o->spectrum[(size_t) p]));
                lines.push_back ({ spec, colour (*o).withAlpha (0.55f) });
                lines.push_back ({ response (*o), colour (*o).withAlpha (0.35f) });
            }
        }

        {
            juce::Graphics::ScopedSaveState save (g);
            g.reduceClipRegion (plot.toNearestInt());
            juce::Path own;
            own.startNewSubPath (plot.getX(), plot.getBottom());
            for (int p = 0; p < kPoints; ++p) own.lineTo (xAt (p), specY (mine[(size_t) p]));
            own.lineTo (plot.getRight(), plot.getBottom());
            g.setColour (colour (e).withAlpha (0.16f));
            g.fillPath (own);

            const float w = plot.getWidth() / (kPoints - 1);
            for (int p = 0; p < kPoints; ++p)
            {
                const float s = combined[(size_t) p], x = xAt (p), y = specY (mine[(size_t) p]);
                if (s < 0.02f) continue;
                const auto c = juce::Colour (0xff8a1246).interpolatedWith (juce::Colour (0xffff3a1f), s).withAlpha (0.35f + 0.6f * s);
                g.setGradientFill (juce::ColourGradient (c, x, y, c.withAlpha (0.08f), x, plot.getBottom(), false));
                g.fillRect (x - w * 0.5f, y, w, plot.getBottom() - y);
            }
            for (auto& l : lines)
            {
                g.setColour (l.second);
                g.strokePath (l.first, juce::PathStrokeType (1.2f));
            }
            g.setColour (juce::Colours::white);
            g.strokePath (response (e), juce::PathStrokeType (2.5f));
        }

        for (int b = 0; b < kBands; ++b)
        {
            if (val ("on", b) < 0.5f) continue;
            const auto r = juce::Rectangle<float> (20.0f, 20.0f).withCentre (node (b));
            g.setColour (b == sel ? colour (e) : juce::Colour (0xffb0b0b0));
            g.fillEllipse (r);
            g.setColour (juce::Colours::black);
            g.drawText (juce::String (b + 1), r, juce::Justification::centred);
        }

        for (int i = 0; i < 7; ++i)
        {
            const bool lit = i < 6 ? (int) val ("t", sel) == i : e.checking();
            g.setColour (lit ? colour (e) : juce::Colour (0xff474747));
            g.fillRect (chip (i));
            g.setColour (lit ? juce::Colours::black : juce::Colours::white);
            g.drawText (i < 6 ? kTypes[i] : "Overlap", chip (i), juce::Justification::centred);
        }
        g.setColour (juce::Colours::white);
        g.drawText (e.label() + "    Band " + juce::String (sel + 1) + "    " + juce::String (juce::roundToInt (val ("f", sel))) + " Hz    "
                        + juce::String (val ("g", sel), 1) + " dB    Q " + juce::String (val ("q", sel), 2),
                    196, 8, 460, 20, juce::Justification::left);
        g.setColour (juce::Colours::grey);
        g.drawText ("Double-click to add or remove a band", 660, 8, 250, 20, juce::Justification::right);
        g.drawText ("Tracks", 8, 8, 180, 20, juce::Justification::left);
    }

    void mouseDown (const juce::MouseEvent& m) override
    {
        const auto pos = m.position / scale();
        t();
        {
            const juce::ScopedLock sl (eq.hub->lock);
            for (int i = 0; i < 8 && scroll + i < eq.hub->all.size(); ++i)
            {
                if (! row (i).contains (pos)) continue;
                auto* o = eq.hub->all[scroll + i];
                if (pos.x >= 36.0f) { target = o; heat.clear(); hidden.removeFirstMatchingValue (o); }
                else if (hidden.contains (o)) hidden.removeFirstMatchingValue (o);
                else hidden.add (o);
                return;
            }
        }
        for (int i = 0; i < 6; ++i)
            if (chip (i).contains (pos)) { change (Eq::id ("t", sel), (float) i); return; }
        if (chip (6).contains (pos)) { change ("check", t().checking() ? 0.0f : 1.0f); return; }
        const int hit = nodeAt (pos);
        if (hit < 0) return;
        sel = hit;
        dragging = true;
        param (Eq::id ("f", sel))->beginChangeGesture();
        param (Eq::id ("g", sel))->beginChangeGesture();
    }
    void mouseDrag (const juce::MouseEvent& m) override
    {
        t();
        if (! dragging) return;
        const auto pos = m.position / scale();
        set (param (Eq::id ("f", sel)), freqAt (pos.x));
        if (val ("t", sel) < 2.5f) set (param (Eq::id ("g", sel)), gainAt (pos.y));
    }
    void mouseUp (const juce::MouseEvent&) override
    {
        t();
        if (! dragging) return;
        dragging = false;
        param (Eq::id ("f", sel))->endChangeGesture();
        param (Eq::id ("g", sel))->endChangeGesture();
    }
    void mouseDoubleClick (const juce::MouseEvent& m) override
    {
        const auto pos = m.position / scale();
        if (! plot.contains (pos)) return;
        const int hit = nodeAt (pos);
        if (hit >= 0) { change (Eq::id ("on", hit), 0.0f); return; }
        for (int b = 0; b < kBands; ++b)
        {
            if (val ("on", b) > 0.5f) continue;
            sel = b;
            change (Eq::id ("t", b), 0.0f);
            change (Eq::id ("f", b), freqAt (pos.x));
            change (Eq::id ("g", b), gainAt (pos.y));
            change (Eq::id ("on", b), 1.0f);
            return;
        }
    }
    void mouseWheelMove (const juce::MouseEvent& m, const juce::MouseWheelDetails& w) override
    {
        if (m.position.x / scale() < 190.0f)
        {
            const juce::ScopedLock sl (eq.hub->lock);
            scroll = juce::jlimit (0, juce::jmax (0, eq.hub->all.size() - 8), scroll + (w.deltaY < 0 ? 1 : -1));
            return;
        }
        change (Eq::id ("q", sel), juce::jlimit (0.2f, 8.0f, val ("q", sel) * std::pow (2.0f, w.deltaY)));
    }
    void timerCallback() override { repaint(); }
};

juce::AudioProcessorEditor* Eq::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Eq(); }
