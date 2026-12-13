using Xunit;

namespace Ormesh.Tests;

public class OrmeshReadingTests
{
    [Theory]
    [InlineData("nup sudur", "The cat sleeps.")]
    [InlineData("emet ludhugap kitezeves", "The mother sees the two boats.")]
    [InlineData("sithejerek pulat zharuchagadur", "The snakes bit the horse.")]
    [InlineData("liner ebishkywosar", "The friends will not wait.")]
    public void ReadsSimpleSentences(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));

    [Theory]
    [InlineData("zigezhinik", "We (dual exclusive) laughed.")]
    [InlineData("zhalothapkywath", "You (singular) do not know us (inclusive).")]
    [InlineData("kitherebishejin", "I will take you (dual), reportedly.")]
    [InlineData("zhathakunatkywomunar", "You (plural) did not hear us (exclusive), apparently.")]
    [InlineData("kilewelejedeth", "We (dual inclusive) found you (singular).")]
    public void ReadsPronounsFromMarkers(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));

    [Theory]
    [InlineData("obulobgashruga keze kes upejededer", "The 64 red knives fell.")]
    [InlineData("obon akrawon akhy dhinilobgazhakruchi nythi urgap zherijizhisheser", "The 4 big kings will fear the 101 black wolves.")]
    [InlineData("dhinilzhaghgashi deshi chivek richijik mezezhik zharunoghatkywuruk", "The 17 young birds did not eat the two small fishes.")]
    [InlineData("dhinildhingazhdhinruga mora zot khomshejeder", "The 215 old trees die, reportedly.")]
    public void ReadsNumeralsAndAgreement(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));

    [Theory]
    [InlineData("gozhosh urgarosok akhywosh ilejijik puladugos zharudykhatshejirik", "The enemy's wolves killed the king's two fast horses, reportedly.")]
    [InlineData("torugatharosh tabos upejishet", "Your (plural) father's house will fall.")]
    [InlineData("pavuwun dhine jekhethep zhatabotkywaduk", "My two hands do not carry your (singular) 5 spears.")]
    [InlineData("emedereleresh linereserek zhivanosh nygososh rekhes zhasojishuwadur", "Our (inclusive) mothers' friends called the hunter's child's dog.")]
    public void ReadsPossessors(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));

    [Theory]
    [InlineData("obomu siben zhivanok jekheth zheserebetkywat", "Did the 4 good hunters not take your (singular) spear?")]
    [InlineData("akrawonukmu dhumuk lirishkywosuk", "Will the two big people not sing?")]
    [InlineData("nesenijethikmi", "Do you (dual) love me?")]
    [InlineData("deshemi zhivanosh emedes ghyzhith zhagulzhaghgashruchi nythi sithejep zherijitkywos", "Does the young hunter's mother not fear the 50 black snakes that swim?")]
    public void ReadsQuestions(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));

    [Theory]
    [InlineData("napurywadakh syl vunoghatkyjith bargo khomados", "The man that did not eat the honey that I made died.")]
    [InlineData("akhywosh gozharosok zhasodykhatkywakh dhinilzhakrugon takhon bargo lininesh zhubawuk ludhugosap kitabotushejeser", "The 77 strong men that the king's enemies did not kill will carry my friend's two wet boats, reportedly.")]
    [InlineData("zhanajishuwadakhmu mevilgashon nyk dagatkywomosar", "Did the 9 children that we (exclusive) called not come, apparently?")]
    [InlineData("obagok rizevetkywakh akhywunarosh zhagulgashon zhivanosok urk zhasodykhadur", "Our (exclusive) king's 8 hunters that the bear did not see killed the wolf.")]
    [InlineData("zhivanosh linesek serebedekh puladugap kiruwarzhith urk virijep viwelejishkywur", "The wolf that follows the two horses that the hunter's friend took will not find the river.")]
    public void ReadsRelativeClauses(string ormesh, string english) => Assert.Equal(english, Translator.ToEnglish(ormesh));
}
